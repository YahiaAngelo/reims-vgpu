//! What a window's render thread presents through where the display's sink presents the frames
//! itself, over a Vulkan swapchain of the window's surface: on Linux always, on macOS on the
//! Vulkan platform (`FrameSink::presents`). The sink makes a [`Presenter`] over the window
//! ([`VulkanTarget`]: SDL's window on Linux, the window's `CAMetalLayer` on macOS), and the render
//! thread has it draw each frame ([`Presenting`]).
//!
//! **The presenter's life.** At its first draw the render thread asks the sink for a presenter;
//! without one (no swapchain on this host) it never draws, and the window stays empty. Each draw
//! has the presenter draw the current frame into its next image and present it
//! ([`Presenter::draw`]): taking the image is the pacing, at the screen's own rate. Where no image
//! came in time the render thread tries again after [`RETRY`]. A presenter that can draw no more
//! ([`Drawn::Ended`]: its surface is lost) is let go, and the next draw asks the sink for a new
//! one, up to [`RENEWALS`] times in a row without a frame presented; the window then stays as it
//! is.
//!
//! **A lost device.** Where the GPU's driver reports the runtime's device lost, which nothing makes
//! again, the presenter can draw no more ([`Drawn::Lost`]): the render thread keeps it to the
//! window's end, unasked, so the window keeps the frame it shows, its swapchain makes no Vulkan
//! call on the lost device since, and no presenter is made again: one would make a new surface and
//! swapchain on the lost device.

use std::time::Duration;

use ash::vk;

use crate::decor::Decoration;
use crate::handle::{DrawnCursor, PixelRect};

/// How long the render thread waits before it draws again where no image came in time: about a
/// refresh at 120 Hz. Before it answers [`Drawn::Retry`] for want of an image, the presenter has
/// waited for one, up to 33 ms, and drawn as soon as the presentation engine gave one back
/// (`reims_vgpu_vulkan::swapchain`): where the engine has every image queued or shown, the draws
/// follow the screen's pace, not this one.
pub(crate) const RETRY: Duration = Duration::from_millis(8);

/// How many presenters in a row the render thread makes again after one ends, with no frame
/// presented between: past that, the window stays as it is.
const RENEWALS: u32 = 3;

/// What a draw did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drawn {
    /// The frame was drawn and presented.
    Presented,
    /// Nothing was drawn: the display has ended, or refused the encode. The image taken is kept
    /// for the next draw.
    Nothing,
    /// No image came in time: the draw is tried again.
    Retry,
    /// The presenter can draw no more: the render thread asks the sink for a new one at its next
    /// draw (the module doc).
    Ended,
    /// The presenter can draw no more, its GPU device lost, which nothing makes again: the render
    /// thread keeps it to the window's end, and the window keeps the frame it shows (the module
    /// doc, "A lost device").
    Lost,
}

/// What a window's render thread presents through: the sink's, over the window's swapchain.
pub trait Presenter: Send {
    /// Draws the display's current frame into the next image of `drawable` pixels (width,
    /// height), over `region` of it, clearing the rest, with `cursor` over it where the window
    /// draws the guest's cursor, and presents it. Blocks only for the next image, up to a few
    /// frames.
    fn draw(
        &mut self,
        drawable: (u64, u64),
        region: PixelRect,
        cursor: Option<&DrawnCursor>,
    ) -> Drawn;

    /// [`Presenter::draw`], with `decoration` drawn where given: the frame turned into `region`
    /// and the button bar beside it ([`crate::decor`]). A presenter that draws no decoration
    /// draws the frame as [`Presenter::draw`] does; only a window with a control asks for one.
    fn draw_decorated(
        &mut self,
        drawable: (u64, u64),
        region: PixelRect,
        cursor: Option<&DrawnCursor>,
        decoration: Option<&Decoration>,
    ) -> Drawn {
        let _ = decoration;
        self.draw(drawable, region, cursor)
    }
}

/// What makes a window's Vulkan surface, on its render thread: on Linux SDL's window, on macOS
/// the window's `CAMetalLayer`.
pub trait VulkanTarget {
    /// The window's surface, made on `instance` (whose commands `get_instance_proc_addr`, the
    /// loader's the instance was made with, looks up), which the caller owns from then on (and
    /// destroys before its instance), or `None` where none is made.
    fn create_surface(
        &self,
        get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
        instance: vk::Instance,
    ) -> Option<vk::SurfaceKHR>;
}

/// A render thread's presenter, made of the sink at the first draw and made again after one ends,
/// up to [`RENEWALS`] times in a row (the module doc).
#[derive(Default)]
pub(crate) struct Presenting {
    /// The presenter, once made.
    presenter: Option<Box<dyn Presenter>>,
    /// The window stays as it is: the sink made no presenter, the presenters ended too many times
    /// in a row, or the presenter's device is lost ([`Drawn::Lost`]).
    ended: bool,
    /// The presenters made again since the last frame presented.
    renewals: Renewals,
}

impl Presenting {
    /// Whether the next draw needs a presenter made first ([`Presenting::make`]).
    pub(crate) fn needs_presenter(&self) -> bool {
        !self.ended && self.presenter.is_none()
    }

    /// Makes the presenter with `make`, the sink's: where it makes none, the window stays as it
    /// is.
    pub(crate) fn make(&mut self, make: impl FnOnce() -> Option<Box<dyn Presenter>>) {
        self.presenter = make();
        self.ended |= self.presenter.is_none();
    }

    /// Has the presenter draw the current frame into an image of `drawable` pixels over
    /// `region`, with `cursor` over it: whether to draw again after [`RETRY`] (no image came in
    /// time). Nothing without a presenter.
    #[cfg_attr(
        all(target_os = "linux", not(test)),
        expect(dead_code, reason = "Linux's render thread draws with its decoration")
    )]
    pub(crate) fn draw(
        &mut self,
        drawable: (u64, u64),
        region: PixelRect,
        cursor: Option<&DrawnCursor>,
    ) -> bool {
        self.draw_decorated(drawable, region, cursor, None)
    }

    /// [`Presenting::draw`], with `decoration` where given ([`Presenter::draw_decorated`]).
    pub(crate) fn draw_decorated(
        &mut self,
        drawable: (u64, u64),
        region: PixelRect,
        cursor: Option<&DrawnCursor>,
        decoration: Option<&Decoration>,
    ) -> bool {
        if self.ended {
            return false;
        }
        let Some(presenter) = self.presenter.as_mut() else {
            return false;
        };
        let drawn = match decoration {
            Some(decoration) => {
                presenter.draw_decorated(drawable, region, cursor, Some(decoration))
            }
            None => presenter.draw(drawable, region, cursor),
        };
        if drawn == Drawn::Lost {
            // Kept to the window's end, asked no more, and no other made (the module doc, "A lost
            // device").
            self.ended = true;
            return false;
        }
        if drawn == Drawn::Ended {
            self.presenter = None;
        }
        if !self.renewals.after(drawn) {
            log::warn!(
                target: "reims_vgpu_window",
                "the window's presenter ended {RENEWALS} times in a row: the window stays as it is"
            );
            self.ended = true;
        }
        drawn == Drawn::Retry
    }
}

/// The presenters a render thread has made again since its last frame presented.
#[derive(Default)]
struct Renewals(u32);

impl Renewals {
    /// Counts what a draw did: whether the render thread may make a new presenter, where it
    /// needs one.
    fn after(&mut self, drawn: Drawn) -> bool {
        match drawn {
            Drawn::Presented => self.0 = 0,
            Drawn::Ended => self.0 = self.0.saturating_add(1),
            Drawn::Nothing | Drawn::Retry | Drawn::Lost => {}
        }
        self.0 <= RENEWALS
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;

    /// A presenter that answers what it is told, in order, then `Presented`.
    struct Scripted(VecDeque<Drawn>);

    impl Presenter for Scripted {
        fn draw(
            &mut self,
            _drawable: (u64, u64),
            _region: PixelRect,
            _cursor: Option<&DrawnCursor>,
        ) -> Drawn {
            self.0.pop_front().unwrap_or(Drawn::Presented)
        }
    }

    /// A presenter answering `drawn` in order.
    fn scripted(drawn: &[Drawn]) -> Option<Box<dyn Presenter>> {
        Some(Box::new(Scripted(drawn.iter().copied().collect())))
    }

    /// A region.
    const REGION: PixelRect = PixelRect {
        x: 0,
        y: 0,
        width: 4,
        height: 4,
    };

    /// A presenter that ends is made again, up to [`RENEWALS`] times in a row, and a frame
    /// presented starts the count again
    #[test]
    fn an_ended_presenter_is_made_again_a_few_times() {
        let mut r = Renewals::default();
        for _ in 0..RENEWALS {
            assert!(r.after(Drawn::Ended));
            assert!(r.after(Drawn::Retry) && r.after(Drawn::Nothing));
        }
        assert!(r.after(Drawn::Presented));
        for _ in 0..RENEWALS {
            assert!(r.after(Drawn::Ended));
        }
        assert!(!r.after(Drawn::Ended), "the window stays as it is");
    }

    /// The presenter is made at the first draw and kept; a draw with no image asks for a retry;
    /// one that ends is made again at the next draw; a sink that makes none leaves the window as
    /// it is, asked no more
    #[test]
    fn presenting_makes_keeps_and_renews_the_presenter() {
        let mut p = Presenting::default();
        assert!(p.needs_presenter());
        p.make(|| scripted(&[Drawn::Retry, Drawn::Presented, Drawn::Ended]));
        assert!(!p.needs_presenter());
        assert!(p.draw((4, 4), REGION, None), "no image: a retry");
        assert!(!p.draw((4, 4), REGION, None));
        assert!(!p.draw((4, 4), REGION, None));
        assert!(p.needs_presenter(), "an ended presenter is made again");
        p.make(|| None);
        assert!(
            !p.needs_presenter(),
            "no presenter: the window stays as it is"
        );
        assert!(!p.draw((4, 4), REGION, None));
    }

    /// Presenters that end too many times in a row leave the window as it is
    #[test]
    fn presenters_ending_in_a_row_leave_the_window_as_it_is() {
        let mut p = Presenting::default();
        for _ in 0..=RENEWALS {
            assert!(p.needs_presenter());
            p.make(|| scripted(&[Drawn::Ended]));
            p.draw((4, 4), REGION, None);
        }
        assert!(!p.needs_presenter());
    }

    /// A presenter whose GPU device is lost, counting its draws in `draws` and its drop in
    /// `dropped`.
    struct Losing {
        draws: std::sync::Arc<std::sync::atomic::AtomicU32>,
        dropped: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl Presenter for Losing {
        fn draw(
            &mut self,
            _drawable: (u64, u64),
            _region: PixelRect,
            _cursor: Option<&DrawnCursor>,
        ) -> Drawn {
            self.draws.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Drawn::Lost
        }
    }

    impl Drop for Losing {
        fn drop(&mut self) {
            self.dropped
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// A presenter whose device is lost is kept to the window's end, so the window keeps the frame
    /// it shows, and is asked to draw no more; no presenter is made again
    #[test]
    fn a_lost_device_s_presenter_is_kept_and_asked_no_more() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        let draws = Arc::new(AtomicU32::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let mut p = Presenting::default();
        let losing = Losing {
            draws: Arc::clone(&draws),
            dropped: Arc::clone(&dropped),
        };
        p.make(|| Some(Box::new(losing)));
        assert!(!p.draw((4, 4), REGION, None), "no retry");
        for _ in 0..100 {
            assert!(!p.needs_presenter(), "none made again");
            assert!(!p.draw((4, 4), REGION, None));
        }
        assert_eq!(draws.load(Ordering::SeqCst), 1, "asked once, at the loss");
        assert!(
            p.presenter.is_some() && !dropped.load(Ordering::SeqCst),
            "kept"
        );
        drop(p);
        assert!(dropped.load(Ordering::SeqCst), "let go at the window's end");
    }
}
