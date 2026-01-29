import ttnn
from mobilenet.tt.blocks import TtDWSeparable, TtConv2D 

class TtMobileNetV1:
    def __init__(self, state_dict, conv2d_config, device, batch_size, num_classes: int = 1000):
        self.state_dict = state_dict
        self.device = device
        self.num_classes = num_classes
        self.conv_config = conv2d_config
        self.batch_size = batch_size

        self.conv0 = TtConv2D(
            weight=self.state_dict["conv0.weight"],
            in_channels=3,
            out_channels=32,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False,
            device=self.device,
            batch_size=self.batch_size,
            conv_config=self.conv_config["conv0"]
        )

        self.ds0 = TtDWSeparable(
            state_dict=self.state_dict,
            idx=0,
            in_channels=32,
            out_channels=64,
            stride=1,
            device=self.device,
            batch_size=self.batch_size,
            conv_config=self.conv_config
        )

        self.ds1 = TtDWSeparable(self.state_dict, 1, 64, 128, 2, self.device, self.batch_size, self.conv_config)
        self.ds2 = TtDWSeparable(self.state_dict, 2, 128, 128, 1, self.device, self.batch_size, self.conv_config)

        self.ds3 = TtDWSeparable(self.state_dict, 3, 128, 256, 2, self.device, self.batch_size, self.conv_config)
        self.ds4 = TtDWSeparable(self.state_dict, 4, 256, 256, 1, self.device, self.batch_size, self.conv_config)

        self.ds5 = TtDWSeparable(self.state_dict, 5, 256, 512, 2, self.device, self.batch_size, self.conv_config)

        self.ds6  = TtDWSeparable(self.state_dict, 6,  512, 512, 1, self.device, self.batch_size, self.conv_config)
        self.ds7  = TtDWSeparable(self.state_dict, 7,  512, 512, 1, self.device, self.batch_size, self.conv_config)
        self.ds8  = TtDWSeparable(self.state_dict, 8,  512, 512, 1, self.device, self.batch_size, self.conv_config)
        self.ds9  = TtDWSeparable(self.state_dict, 9,  512, 512, 1, self.device, self.batch_size, self.conv_config)
        self.ds10 = TtDWSeparable(self.state_dict, 10, 512, 512, 1, self.device, self.batch_size, self.conv_config)

        self.ds11 = TtDWSeparable(self.state_dict, 11, 512, 1024, 2, self.device, self.batch_size, self.conv_config)
        self.ds12 = TtDWSeparable(self.state_dict, 12, 1024, 1024, 1, self.device, self.batch_size, self.conv_config)

        self.fc_weight = self.state_dict["classifier.weight"]  # [num_classes, 1024]
        self.fc_bias = self.state_dict["classifier.bias"]      # [num_classes]

    def forward(self, x: ttnn._ttnn.tensor.Tensor) -> ttnn._ttnn.tensor.Tensor:

        x, _, _ = self.conv0(x)

        # DepthwiseSeparable blocks
        x = self.ds0(x)
        x = self.ds1(x)
        x = self.ds2(x)
        x = self.ds3(x)
        x = self.ds4(x)
        x = self.ds5(x)
        x = self.ds6(x)
        x = self.ds7(x)
        x = self.ds8(x)
        x = self.ds9(x)
        x = self.ds10(x)
        x = self.ds11(x)
        x = self.ds12(x)
  
        x = ttnn.avg_pool2d(  
            input_tensor=x,  
            batch_size=self.batch_size,  
            input_h=7,  
            input_w=7,  
            channels=x.shape[3],  
            kernel_size=[7, 7],   
            stride=[7, 7],  
            padding=[0, 0],  
            output_layout=ttnn.TILE_LAYOUT 
        )
        x = ttnn.reshape(x, (x.shape[2], x.shape[3]))  # flatten, (N, 1024)
        x = ttnn.linear(x, self.fc_weight, bias=self.fc_bias, transpose_b=True)

        return x