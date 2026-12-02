import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config
from typing import Dict, Optional


# --- DropPath (Stochastic Depth) ---
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob

        # Shape: (batch_size, 1, 1, 1).
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)

        # Keep the mask on the input device.
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)

        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


class Residual(nn.Module):
    """
    Herhangi bir nn.Module bloğunu Residual (x + F(x)) yapısına çevirir.
    DropPath desteği ile birlikte gelir.
    """
    def __init__(self, fn, drop_path=0.0):
        super().__init__()
        self.fn = fn
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        return x + self.drop_path(self.fn(x))

class AutoAdapter(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        if in_c != out_c:
            self.conv = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, bias=False),
                nn.BatchNorm2d(out_c)
            )
        else:
            self.conv = nn.Identity()

    def forward(self, x, target_size: torch.Size):
        x = self.conv(x)
        if x.shape[2:] != target_size:
            x = F.interpolate(x, size=target_size, mode='nearest')
        return x


class NASLayerBlock(nn.Module):
    def __init__(self, layer: nn.Module, adapter: Optional[nn.Module], src_idx: int, layer_idx: int):
        super().__init__()
        self.layer = layer
        self.adapter = adapter
        self.src_idx = src_idx
        self.layer_idx = layer_idx

    def forward(self, x: torch.Tensor, features: Dict[int, torch.Tensor]) -> torch.Tensor:
        out = self.layer(x)
        if self.adapter is not None:
            skip_val = features.get(self.src_idx)
            if skip_val is not None:
                out = out + self.adapter(skip_val, out.shape[2:])
        return out


class NASModelBuilder(nn.Module):
    def __init__(self, architecture, *, in_channels=Config.INPUT_CHANNELS, base_channels=Config.BASE_CHANNELS,
                 num_classes=Config.NUM_CLASSES):
        super(NASModelBuilder, self).__init__()
        self.architecture = architecture
        self.num_classes = num_classes
        self.num_layers = len(architecture)

        # Read DropPath settings from the config.
        self.drop_path_max = getattr(Config, 'DROP_PATH_PROB', 0.1)

        self.stem = nn.Sequential(
            # Downsample the input to reduce memory use.
            nn.Conv2d(in_channels, base_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.SiLU(inplace=True)
        )

        self.layer_configs = {-1: base_channels}
        self.blocks = nn.ModuleList()

        for i in range(self.num_layers):
            op_id = architecture[i][0]
            src_idx = architecture[i][1]
            prev_idx = i - 1
            in_c = self.layer_configs.get(prev_idx, base_channels)
            out_c = in_c
            stride = 1
            if op_id in [5, 6]:
                out_c = min(in_c * 2, 512)
                stride = 2

            # --- LINEAR DROP PATH ---
            # Increase the drop probability with depth.
            current_drop_prob = self.drop_path_max * (i / max(1, self.num_layers - 1))

            # Pass the probability to the layer.
            layer = self._make_op(op_id, in_c, out_c, stride, drop_prob=current_drop_prob)
            self.layer_configs[i] = out_c

            adapter = None
            if src_idx >= -1 and src_idx != prev_idx:
                src_c = self.layer_configs.get(src_idx, base_channels)
                adapter = AutoAdapter(src_c, out_c)

            block = NASLayerBlock(layer, adapter, src_idx, i)
            self.blocks.append(block)

        last_c = self.layer_configs[self.num_layers - 1]
        self.final_channels = 1280

        self.final_head = nn.Sequential(
            nn.Conv2d(last_c, self.final_channels, 1, bias=False),
            nn.BatchNorm2d(self.final_channels),
            nn.SiLU(inplace=True)
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=getattr(Config, 'DROPOUT_RATE', 0.2)),
            nn.Linear(self.final_channels, num_classes)
        )

        self._init_weights()

    def _make_op(self, op_id, in_c, out_c, stride, drop_prob=0.0):
        # Build the base block.
        block = None

        if op_id == 0:  # nor_conv_3x3
            block = nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.SiLU(inplace=True)
            )
        elif op_id == 1:  # nor_conv_1x1
            block = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_c),
                nn.SiLU(inplace=True)
            )
        elif op_id == 2:  # sep_conv_3x3
            block = nn.Sequential(
                nn.Conv2d(in_c, in_c, 3, stride, 1, groups=in_c, bias=False),
                nn.Conv2d(in_c, out_c, 1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.SiLU(inplace=True)
            )
        elif op_id == 3:  # MBConv includes a residual path.
            return MBConv(in_c, out_c, 5, stride, expand_ratio=4, drop_path=drop_prob)

        elif op_id == 4:  # dil_conv_3x3
            block = nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, stride, 2, dilation=2, bias=False),
                nn.BatchNorm2d(out_c),
                nn.SiLU(inplace=True)
            )
        elif op_id in [5, 6]:  # Pooling
            pool = nn.MaxPool2d(3, stride, 1) if op_id == 5 else nn.AvgPool2d(3, stride, 1)
            layers = [pool]
            if in_c != out_c:  # Match the channel count.
                layers.extend([
                    nn.Conv2d(in_c, out_c, 1, bias=False),
                    nn.BatchNorm2d(out_c),
                    nn.SiLU(inplace=True)
                ])
            block = nn.Sequential(*layers)

        elif op_id == 7:  # Skip Connect
            layers = []
            if stride > 1: layers.append(nn.AvgPool2d(3, stride, 1))
            if in_c != out_c: layers.append(nn.Conv2d(in_c, out_c, 1, bias=False))
            # Skip connections already provide a residual path.
            return nn.Sequential(*layers) if layers else nn.Identity()

        # Wrap eligible blocks with a residual connection.
        if block is not None:
            if stride == 1 and in_c == out_c and op_id not in [3, 5, 6, 7]:
                return Residual(block, drop_path=drop_prob)
            else:
                return block

        return nn.Identity()

    def forward(self, x):
        features: Dict[int, torch.Tensor] = {}
        x = self.stem(x)
        features[-1] = x
        prev = x
        for block in self.blocks:
            prev = block(prev, features)
            features[block.layer_idx] = prev
        x = self.final_head(prev)
        x = self.global_pool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super().__init__()
        reduced_channels = max(in_channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, reduced_channels, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(reduced_channels, in_channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x)


class MBConv(nn.Module):
    def __init__(self, in_c, out_c, kernel_size, stride, expand_ratio=4, drop_path=0.0):
        super().__init__()
        hidden_dim = in_c * expand_ratio
        self.use_res_connect = stride == 1 and in_c == out_c

        # DropPath module.
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_c, hidden_dim, 1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.SiLU(inplace=True)
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride,
                      padding=kernel_size // 2, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
        ])
        layers.append(SEBlock(hidden_dim))
        layers.extend([
            nn.Conv2d(hidden_dim, out_c, 1, bias=False),
            nn.BatchNorm2d(out_c)
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.drop_path(self.block(x))
        return self.block(x)