//! CUDA streams and events managed by LibTorch.

use std::ffi::{CStr, c_char, c_void};
use std::ptr::{self, NonNull};

use anyhow::{Result, bail};
use tch::Tensor;

unsafe extern "C" {
    fn trainkit_cuda_stream_current(device: i32, out: *mut CudaStream) -> *const c_char;
    fn trainkit_cuda_stream_default(device: i32, out: *mut CudaStream) -> *const c_char;
    fn trainkit_cuda_stream_pooled(
        device: i32,
        high_priority: bool,
        out: *mut CudaStream,
    ) -> *const c_char;
    fn trainkit_cuda_stream_enter(stream: &CudaStream, out: *mut *mut c_void) -> *const c_char;
    fn trainkit_cuda_stream_exit(guard: *mut c_void);
    fn trainkit_cuda_stream_raw(stream: &CudaStream, out: *mut *mut c_void) -> *const c_char;
    fn trainkit_cuda_stream_query(stream: &CudaStream, out: *mut bool) -> *const c_char;
    fn trainkit_cuda_stream_sync(stream: &CudaStream) -> *const c_char;
    fn trainkit_cuda_stream_record_tensor(
        stream: &CudaStream,
        tensor: *const c_void,
    ) -> *const c_char;

    fn trainkit_cuda_event_new(timing: bool, out: *mut *mut c_void) -> *const c_char;
    fn trainkit_cuda_event_drop(event: *mut c_void);
    fn trainkit_cuda_event_record(event: *mut c_void, stream: &CudaStream) -> *const c_char;
    fn trainkit_cuda_event_wait(event: *const c_void, stream: &CudaStream) -> *const c_char;
    fn trainkit_cuda_event_query(event: *const c_void, out: *mut bool) -> *const c_char;
    fn trainkit_cuda_event_sync(event: *const c_void) -> *const c_char;
    fn trainkit_cuda_event_elapsed(
        start: *const c_void,
        end: *const c_void,
        out: *mut f64,
    ) -> *const c_char;
}

fn check(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        // The bridge owns this thread-local string until the next bridge error.
        bail!(
            "LibTorch CUDA: {}",
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        );
    }
    Ok(())
}

/// A non-owning handle to a CUDA stream managed by LibTorch.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CudaStream {
    id: i64,
    device: i32,
}

impl CudaStream {
    fn from_bridge(
        device: usize,
        get: impl FnOnce(i32, *mut Self) -> *const c_char,
    ) -> Result<Self> {
        let device = i32::try_from(device)?;
        let mut stream = Self { id: 0, device };
        check(get(device, &mut stream))?;
        Ok(stream)
    }

    /// Returns the calling thread's current stream on this device.
    pub fn current(device: usize) -> Result<Self> {
        Self::from_bridge(device, |device, out| unsafe {
            trainkit_cuda_stream_current(device, out)
        })
    }

    /// Returns the device's default stream.
    pub fn default_stream(device: usize) -> Result<Self> {
        Self::from_bridge(device, |device, out| unsafe {
            trainkit_cuda_stream_default(device, out)
        })
    }

    /// Acquires a stream from LibTorch's round-robin pool. The pool can reuse a
    /// stream while handles to it still exist.
    pub fn pooled(device: usize, high_priority: bool) -> Result<Self> {
        Self::from_bridge(device, |device, out| unsafe {
            trainkit_cuda_stream_pooled(device, high_priority, out)
        })
    }

    pub fn device_index(&self) -> usize {
        self.device as usize
    }

    /// Returns the borrowed native CUDA stream handle. The default stream may
    /// be represented by a null pointer. The caller must leave ownership with
    /// LibTorch.
    pub fn as_raw(&self) -> Result<*mut c_void> {
        let mut handle = ptr::null_mut();
        check(unsafe { trainkit_cuda_stream_raw(self, &mut handle) })?;
        Ok(handle)
    }

    /// Runs a synchronous closure with this stream and device current on the
    /// calling thread. The previous state is restored on return or unwind.
    pub fn with_current<T>(&self, f: impl FnOnce() -> T) -> Result<T> {
        struct Guard(*mut c_void);
        impl Drop for Guard {
            fn drop(&mut self) {
                unsafe { trainkit_cuda_stream_exit(self.0) }
            }
        }

        let mut guard = ptr::null_mut();
        check(unsafe { trainkit_cuda_stream_enter(self, &mut guard) })?;
        let _guard = Guard(guard);
        Ok(f())
    }

    /// Returns whether all previously enqueued work is complete.
    pub fn query(&self) -> Result<bool> {
        let mut ready = false;
        check(unsafe { trainkit_cuda_stream_query(self, &mut ready) })?;
        Ok(ready)
    }

    /// Blocks the calling thread until previously enqueued work completes.
    pub fn synchronize(&self) -> Result<()> {
        check(unsafe { trainkit_cuda_stream_sync(self) })
    }

    /// Tells the caching allocator that this stream uses the Tensor's storage.
    /// Use events to order producer and consumer work across streams.
    pub fn record_stream(&self, tensor: &Tensor) -> Result<()> {
        check(unsafe { trainkit_cuda_stream_record_tensor(self, tensor.as_ptr().cast()) })
    }

    /// Enqueues a wait for the event's most recent recording on this stream.
    /// An event that has never been recorded has no effect.
    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        check(unsafe { trainkit_cuda_event_wait(event.handle.as_ptr(), self) })
    }
}

/// An owned LibTorch CUDA event. The first recording selects its CUDA device.
#[derive(Debug)]
pub struct CudaEvent {
    handle: NonNull<c_void>,
}

impl CudaEvent {
    pub fn new(enable_timing: bool) -> Result<Self> {
        let mut event = ptr::null_mut();
        check(unsafe { trainkit_cuda_event_new(enable_timing, &mut event) })?;
        Ok(Self {
            handle: NonNull::new(event).expect("successful CUDA event creation returned null"),
        })
    }

    /// Enqueues a recording after the stream's previously submitted work.
    pub fn record(&mut self, stream: &CudaStream) -> Result<()> {
        check(unsafe { trainkit_cuda_event_record(self.handle.as_ptr(), stream) })
    }

    /// Returns whether the most recent recording has completed. A fresh event
    /// reports completion.
    pub fn query(&self) -> Result<bool> {
        let mut ready = false;
        check(unsafe { trainkit_cuda_event_query(self.handle.as_ptr(), &mut ready) })?;
        Ok(ready)
    }

    /// Blocks the calling thread until the most recent recording completes.
    pub fn synchronize(&self) -> Result<()> {
        check(unsafe { trainkit_cuda_event_sync(self.handle.as_ptr()) })
    }

    /// Returns the time in milliseconds from this event to `end`. Both events
    /// must have timing enabled and completed recordings on the same device.
    pub fn elapsed_time(&self, end: &Self) -> Result<f64> {
        let mut elapsed = 0.;
        check(unsafe {
            trainkit_cuda_event_elapsed(self.handle.as_ptr(), end.handle.as_ptr(), &mut elapsed)
        })?;
        Ok(elapsed)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        unsafe { trainkit_cuda_event_drop(self.handle.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{Cuda, Device, Kind};

    #[test]
    fn streams_and_events_interoperate_with_tch() -> Result<()> {
        assert!(CudaStream::current(usize::MAX).is_err());
        if !Cuda::is_available() {
            return Ok(());
        }
        assert!(CudaStream::current(Cuda::device_count() as usize).is_err());

        let original = CudaStream::current(0)?;
        let default = CudaStream::default_stream(0)?;
        let pooled = CudaStream::pooled(0, false)?;
        assert_ne!(pooled.as_raw()?, default.as_raw()?);
        assert_eq!(pooled.device_index(), 0);

        let mut start = CudaEvent::new(true)?;
        let mut end = CudaEvent::new(true)?;
        assert!(start.query()?);
        let tensor = pooled.with_current(|| -> Result<_> {
            assert_eq!(CudaStream::current(0)?, pooled);
            default.with_current(|| assert_eq!(CudaStream::current(0).unwrap(), default))?;
            assert_eq!(CudaStream::current(0)?, pooled);
            start.record(&pooled)?;
            let tensor = Tensor::f_ones([64], (Kind::Float, Device::Cuda(0)))?;
            end.record(&pooled)?;
            Ok(tensor)
        })??;
        assert_eq!(CudaStream::current(0)?, original);

        // Other tests can enqueue work on the shared default stream.
        let consumer = CudaStream::pooled(0, true)?;
        assert_ne!(consumer, pooled);
        consumer.wait_event(&end)?;
        consumer.record_stream(&tensor)?;
        let result = consumer.with_current(|| tensor.f_sum(Kind::Float))??;
        drop(tensor);
        consumer.synchronize()?;
        assert!(consumer.query()?);
        assert_eq!(result.double_value(&[]), 64.0);
        end.synchronize()?;
        assert!(end.query()?);
        assert!(start.elapsed_time(&end)? >= 0.0);
        assert!(default.record_stream(&Tensor::new()).is_err());

        let unwind = std::panic::catch_unwind(|| {
            let _ = pooled.with_current(|| panic!("test stream restoration"));
        });
        assert!(unwind.is_err());
        assert_eq!(CudaStream::current(0)?, original);
        Ok(())
    }
}
