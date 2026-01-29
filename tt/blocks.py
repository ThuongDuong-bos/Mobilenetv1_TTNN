import ttnn
import math

class TtConv2D:
    def __init__(
        self,
        weight: ttnn._ttnn.tensor.Tensor,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        bias_tensor: ttnn._ttnn.tensor.Tensor | None = None,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
        device=None,
        batch_size=1,
        dtype=ttnn.bfloat16,
        conv_config = None
    ):
        self.weight = weight
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size)
        self.bias_tensor = bias_tensor if bias else None
        self.stride = (stride, stride)
        self.padding = (padding, padding)
        self.dilation = (dilation, dilation)
        self.groups = groups
        self.device = device
        self.dtype = dtype 
        self.batch_size = batch_size
        self.conv_config = conv_config


    def __call__(self, x: ttnn._ttnn.tensor.Tensor) -> ttnn._ttnn.tensor.Tensor:
        if x.shape[1] != 1:
            input_height = x.shape[1]
            input_width = x.shape[2]
        else:
            input_height = int(math.sqrt((x.shape[2] // self.batch_size)))  
            input_width = int(math.sqrt((x.shape[2] // self.batch_size)))

        [x, [h, w]] = ttnn.conv2d(
            input_tensor=x,
            weight_tensor=self.weight,
            bias_tensor=self.bias_tensor,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            device=self.device,
            batch_size=self.batch_size,
            input_height=input_height,
            input_width=input_width,
            conv_config=self.conv_config,
            return_output_dim=True,
            dtype=self.dtype,
            slice_config=ttnn.Conv2dL1FullSliceConfig
        )
        return x, h, w

class TtDWSeparable:
    """
    Depthwise-separable block:
      dw 3x3 (groups=in_channels) -> bn1 -> relu
      pw 1x1                      -> bn2 -> relu
    """

    def __init__(self, 
                 state_dict: dict, 
                 idx: int, 
                 in_channels: int, 
                 out_channels: int, 
                 stride: int = 1, 
                 device=None,
                 batch_size=1,
                 conv_config=None):
        self.device = device
        self.conv_config = conv_config 
        self.batch_size=batch_size

        # Depthwise conv
        self.dw = TtConv2D(
            weight=state_dict[f"ds{idx}.dw.weight"],
            bias_tensor=None,
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False,
            device=device,
            batch_size=self.batch_size,
            conv_config=self.conv_config[f"ds{idx}.dw"] if self.conv_config is not None else None
        )

        # Pointwise conv
        self.pw = TtConv2D(
            weight=state_dict[f"ds{idx}.pw.weight"],
            bias_tensor=None,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            groups=1,
            bias=False,
            device=device,
            batch_size=self.batch_size,
            conv_config=self.conv_config[f"ds{idx}.pw"] if self.conv_config is not None else None
        )

    def __call__(self, x: ttnn._ttnn.tensor.Tensor) -> ttnn._ttnn.tensor.Tensor:
        x, _, _ = self.dw(x)
        x, _, _ = self.pw(x)
        return x