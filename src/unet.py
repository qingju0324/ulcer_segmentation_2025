import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """
    (Conv -> BN -> ReLU) * 2 block used in U-Net.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """
    A small U-Net for binary segmentation.
    in_channels: 3 for RGB image
    out_channels: 1 for binary mask
    """

    def __init__(self, in_channels=3, out_channels=1, features=(64, 128, 256, 512)):
        super().__init__()

        # Down-sampling path
        self.downs = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev_channels = in_channels
        for f in features:
            self.downs.append(DoubleConv(prev_channels, f))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            prev_channels = f

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Up-sampling path
        self.ups = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        rev_features = features[::-1]
        up_in_channels = features[-1] * 2
        for f in rev_features:
            self.ups.append(
                nn.ConvTranspose2d(
                    up_in_channels, f, kernel_size=2, stride=2
                )
            )
            self.up_convs.append(DoubleConv(f * 2, f))
            up_in_channels = f

        # Final 1x1 conv to produce logits
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        # Down path
        for down, pool in zip(self.downs, self.pools):
            x = down(x)
            skip_connections.append(x)
            x = pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Up path
        skip_connections = skip_connections[::-1]
        for idx in range(len(self.ups)):
            x = self.ups[idx](x)
            skip_connection = skip_connections[idx]

            # Handle the case where shapes do not match perfectly due to pooling
            if x.shape != skip_connection.shape:
                x = nn.functional.interpolate(
                    x, size=skip_connection.shape[2:], mode="bilinear", align_corners=False
                )

            x = torch.cat((skip_connection, x), dim=1)
            x = self.up_convs[idx](x)

        # Output logits
        logits = self.final_conv(x)
        return logits
