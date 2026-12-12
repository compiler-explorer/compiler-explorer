# GPU kernel example. Add a target to the compiler options, for example
# --target-accelerator=sm_90 (NVIDIA) or --target-accelerator=gfx942 (AMD),
# then open "Add new... > Device" to see the kernel code.
from max.gpu import global_idx
from max.gpu.host import DeviceContext


def scale_kernel(data: Pointer[Float32, MutAnyOrigin], size: Int32):
    var i = global_idx.x
    if i < Int(size):
        data[unsafe_offset=i] = data[unsafe_offset=i] * 2.0


def main() raises:
    var ctx = DeviceContext()
    var buf = ctx.enqueue_create_buffer[DType.float32](1024)
    ctx.enqueue_function[scale_kernel](buf, Int32(1024), grid_dim=8, block_dim=128)
    ctx.synchronize()
