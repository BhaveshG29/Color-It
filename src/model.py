import torch as t
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm 

class UNet(nn.Module):
    def __init__(self, in_channels=2, out_channels=2):
        '''
        The input x should have Height and Width of at least 16 pixels for this implementation.
        '''
        super().__init__()
         
        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels=in_channels,out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(inplace=True)
        )

        self.enc2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(num_features=128),
            nn.ReLU(inplace=True)
        )

        self.enc3 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(num_features=256),
            nn.ReLU(inplace=True)
        )

        self.enc4 = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(num_features=512),
            nn.ReLU(inplace=True)
        )

        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels=512,out_channels=512, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )

       

        # Decoder
        self.dec4 = nn.Sequential(
             nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
             nn.BatchNorm2d(num_features=512),
             nn.ReLU(inplace=True)
        )

        self.dec3 = nn.Sequential(
            nn.Conv2d(in_channels=512 + 512, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=256),
            nn.ReLU(inplace=True)
        )

        self.dec2 = nn.Sequential(
            nn.Conv2d(in_channels=256+256, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=128),
            nn.ReLU(inplace=True)
        )

        self.dec1 = nn.Sequential(
            nn.Conv2d(in_channels=128 + 128, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(inplace=True)
        )


        # Final Output
        self.out = nn.Conv2d(in_channels=64+64, out_channels=out_channels, kernel_size=3, padding=1)

    def forward(self, x: t.Tensor) -> t.Tensor:

        # Stores original spatial size info of the input image.
        input_size = x.shape[-2:]

        assert input_size[0] >= 16 and input_size[1] >= 16, f"The Height and Width of the Input should be of at least 16 pixels. But instead got {input_size}."

        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        
        # print("e1:", e1.shape)
        # print("e2:", e2.shape)
        # print("e3:", e3.shape)
        # print("e4:", e4.shape)


        # Bottleneck
        b = self.bottleneck(e4)
        # print("b:", b.shape)


        # Decoder
        d4 = F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.dec4(d4)
        d4 = t.cat([d4, e4], dim=1)
        # print("d4:", d4.shape)
        
        d3 = F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(d3)
        d3 = t.cat([d3, e3], dim=1)
        # print("d3:", d3.shape)

        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(d2)
        d2 = t.cat([d2, e2], dim=1)
        # print("d2:", d2.shape)

        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(d1)
        d1 = t.cat([d1, e1], dim=1)
        # print("d1:", d1.shape)


        # Output
        out = self.out(d1)

        # Ensuring Input size == Output Size
        if out.shape[-2:] != input_size:
            out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)

        return out

class Generator(nn.Module):
    '''
    Input: [B, 3, H, W]
    Output: [B, 3, H, W]

    Given an input image(x).
    x should be of the shape [B, 3, H, W].
    x should be in Lab color space already.

    Output Image will a colorized version of x.
    
    '''

    def __init__(self) -> None:
        super().__init__()

        self.unet = UNet(in_channels=1, out_channels=2)
    
    def forward(self, x: t.Tensor) -> t.Tensor:
        assert x.ndim == 4, f"The Input must have the size [B, C, H, W]. Instead got {x.shape}"
        assert x.shape[1] == 3, f"The Input must have 3 Color Channels. Instead got Color Channels as {x.shape[1]}"

        L_gray = x[:, 0, :, :].unsqueeze(dim=1) # Unsqueeze ensures that L has the shape [B, 1, H, W]
        # ab = x[:, 1:, :, :] # [B, 2, H, W]
        
        # print(L.shape)
        # print(ab.shape)

        ab_pred = self.unet(L_gray) 
        
        colored_x = t.cat([L_gray, ab_pred], dim=1)
        return colored_x



class Discriminator(nn.Module):
    """
    Input: [B, 3, H, W] --> Lab channels of image
    Output: [B, 1] --> Discriminator Score per batch

    The discriminator produces a spatial score map and then averages over its spatial dimensions (ie. H, W dimensions) to obtain one score per image.
    No Sigmoid is used as implementated in the DCGAN Paper because the output is consumed directly by the LSGAN least-squares objective. 
    The Discriminator's implementation is SIMILAR to the LSGAN paper.
    """

    def __init__(self, in_channels=3):
        super().__init__()

        self.features = nn.Sequential(
            spectral_norm(nn.Conv2d(in_channels=in_channels,out_channels=64, kernel_size=5, stride=2, padding=2, bias=True)), # spectral_norm implementation in PyTorch resembles implementation in Spectral Norm-GAN. 
            nn.LeakyReLU(0.2, inplace=True), # Same slope as in DCGAN paper


            # [B, 64, ...]
            spectral_norm(nn.Conv2d(in_channels=64, out_channels=128, kernel_size=5, stride=2, padding=2, bias=True)),
            # nn.BatchNorm2d(num_features=128),
            nn.LeakyReLU(0.2, inplace=True),

            # [B, 128, ...]
            spectral_norm(nn.Conv2d(in_channels=128, out_channels=256, kernel_size=5, stride=2, padding=2, bias=True)),
            # nn.BatchNorm2d(num_features=256),
            nn.LeakyReLU(0.2, inplace=True),

            # [B, 256, ...]
            spectral_norm(nn.Conv2d(in_channels=256, out_channels=512, kernel_size=5, stride=2, padding=2, bias=True)),
            # nn.BatchNorm2d(num_features=512),
            nn.LeakyReLU(0.2, inplace=True)
            )

        # Produces a spatial score map.
        self.score = spectral_norm(nn.Conv2d(in_channels=512, out_channels=1, kernel_size=5, stride=1, padding=2, bias=True))
        

    def forward(self, x):
        assert x.ndim == 4, f"Expected input with shape [B, C, H, W], But instead got {x.shape}"
        assert x.shape[1] == 3, f"Expected 3 input channels. But instead got {x.shape[1]}"
        assert x.shape[-2] >= 16 and x.shape[-1] >= 16,  f"Input Height and Width dimensions must be greater than equal to 16. But Instead got {x.shape[-2:]}" 

        features = self.features(x)
        # [B, 1, H2, W2]
        score_map = self.score(features)

        # Removes spatial dependence by Computing the mean across H,W dimensions.
        score = score_map.mean(dim=(2, 3)) # [B, 1, H2, W2] ---> [B, 1]
        
        return score



def weight_initializer(generator, discriminator):
    '''
    Following DCGANs approach for initializing weight.
    I have intialized all the weights from N(0, 0.0004) distribution where N represents Gaussian Distribution.
    '''
    def init_weights(module):
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.BatchNorm2d):
            nn.init.normal_(module.weight, mean=1.0, std=0.02)
            nn.init.zeros_(module.bias)

    generator.apply(init_weights)
    discriminator.apply(init_weights)



def main():
    '''
    Testing the models
    '''

    device = "cuda" if t.cuda.is_available() else "cpu"
    x = t.randn(2, 3, 32, 32, device=device)
    y = t.randn(128, 3, 32, 32, device=device)
    
    model_g = Generator().to(device=device)
    model_d = Discriminator().to(device=device)
    
    weight_initializer(model_g, model_d)
    
    fake_img = model_g(x).clone()
    print("Does Generator preserve shape:",fake_img.shape == x.shape)

    print("Real Image Discriminator's Output:\n", model_d(x).clone())
    print("Fake Image Discriminator's Output:\n", model_d(fake_img).clone(), end="\n\n\n\n")
    
    fake_img2 = model_g(y).clone()
    print("Does Generator preserve shape:",fake_img2.shape == y.shape)
    print("Real Image Discriminator's Output:\n", model_d(y).shape)
    print("Fake Image Discriminator's Output:\n", model_d(fake_img2).shape)

if __name__ == "__main__":
    main()



