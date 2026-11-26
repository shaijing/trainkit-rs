#[link(name = "can_autocast", kind = "static")]
unsafe extern "C" {
    fn can_cuda_bf16_autocast_enter(previous_dtype: &mut i32) -> bool;
    fn can_cuda_bf16_autocast_exit(previous_dtype: i32, previously_enabled: bool);
}

pub fn cuda_bf16<T>(enabled: bool, forward: impl FnOnce() -> T) -> T {
    if !enabled {
        return forward();
    }

    struct Guard {
        previous_dtype: i32,
        previously_enabled: bool,
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            // The saved values come from LibTorch on this same thread.
            unsafe {
                can_cuda_bf16_autocast_exit(self.previous_dtype, self.previously_enabled);
            }
        }
    }

    let mut previous_dtype = 0;
    // LibTorch writes its current CUDA autocast dtype to this local.
    let previously_enabled = unsafe { can_cuda_bf16_autocast_enter(&mut previous_dtype) };
    let _guard = Guard {
        previous_dtype,
        previously_enabled,
    };
    forward()
}
