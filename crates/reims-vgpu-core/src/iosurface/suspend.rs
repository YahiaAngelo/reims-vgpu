//! The device's state for a snapshot of the machine: the registers, and the ids of the mapped
//! surfaces. Everything else is in the guest's memory (the ring, the table, the descriptors and the
//! surfaces' pages), so a resume maps each surface again from its descriptor, as the guest's own
//! map command does. A host-only surface has no guest pages: it comes back empty.
//!
//! The format is this library's own, in little-endian `u64` words: [`MAGIC`], the six registers in
//! [`Registers`](super::regs::Registers)'s order, the count of ids, the ids.

// Guest data flows through here: arithmetic is spelt out.
#![cfg_attr(not(test), deny(clippy::arithmetic_side_effects))]

use std::sync::Arc;
use std::sync::atomic::Ordering;

use parking_lot::Mutex;

use crate::iosurface::device::{HostDeviceCore, QueueState};
use crate::iosurface::regs::{
    REG_DESC_ENABLE, REG_DESCRIPTOR_BASE, REG_RING_BASE, REG_RING_RD_COUNTER, REG_RING_SIZE,
    REG_RING_WR_COUNTER,
};
use crate::iosurface::ring::IoReturn;
use crate::iosurface::table::MAPPING_ID_COUNT;
use crate::num::ToUsize;
use crate::platform::Platform;

/// The blob's first word: `RVGIOSF` and the format's version, 1.
const MAGIC: u64 = u64::from_le_bytes(*b"RVGIOSF\x01");
/// The words before the ids.
const HEADER_WORDS: usize = 8;

/// A blob's words, or why it is refused.
fn parse(state: &[u8]) -> Result<([u64; 6], Vec<u32>), &'static str> {
    let (words, rest) = state.as_chunks::<8>();
    let words: Vec<u64> = words.iter().map(|w| u64::from_le_bytes(*w)).collect();
    let (Some((header, ids)), true) = (words.split_at_checked(HEADER_WORDS), rest.is_empty())
    else {
        return Err("it is cut short");
    };
    let &[magic, r0, r1, r2, r3, r4, r5, count] = header else {
        return Err("it is cut short");
    };
    if magic != MAGIC {
        return Err("it is not one, or another version's");
    }
    if count != ids.len() as u64 {
        return Err("its surfaces are not as many as it says");
    }
    let ids = ids
        .iter()
        .map(|&id| {
            u32::try_from(id)
                .ok()
                .filter(|_| id != 0 && id < MAPPING_ID_COUNT)
        })
        .collect::<Option<Vec<u32>>>()
        .ok_or("it names a surface out of range")?;
    Ok(([r0, r1, r2, r3, r4, r5], ids))
}

impl<P: Platform> HostDeviceCore<P> {
    /// The device's state, once the ring batch it runs is done. The guest must be stopped.
    pub fn suspend_state(&self) -> Vec<u8> {
        let out = Arc::new(Mutex::new(Vec::new()));
        let to = Arc::clone(&out);
        self.on_queue(move |this, st| {
            let r = &this.regs;
            let mut words = vec![MAGIC];
            for register in [
                &r.ring_base,
                &r.ring_size,
                &r.descriptor_base,
                &r.ring_wr_counter,
                &r.ring_rd_counter,
                &r.desc_enable,
            ] {
                words.push(register.load(Ordering::SeqCst));
            }
            let ids: Vec<u64> = (0u64..)
                .zip(&st.slots)
                .filter(|(_, slot)| slot.surface.is_some())
                .map(|(id, _)| id)
                .collect();
            words.push(ids.len() as u64);
            words.extend(ids);
            *to.lock() = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        });
        let state = std::mem::take(&mut *out.lock());
        log::info!("IOSurface device: {} bytes of state", state.len());
        state
    }

    /// Takes a state [`Self::suspend_state`] gave, before the guest runs and before the graphics
    /// device resumes, whose displays look surfaces up here. False, with the device as it was,
    /// where `state` is not one.
    pub fn resume_state(&self, state: &[u8]) -> bool {
        let (registers, ids) = match parse(state) {
            Ok(parsed) => parsed,
            Err(why) => {
                log::warn!("IOSurface device: state refused: {why}");
                return false;
            }
        };
        let [ring_base, ring_size, descriptor_base, written, read, enable] = registers;
        // The base first: it unmaps a ring this device has, and the read counter is taken only
        // without one.
        self.mmio_write(REG_RING_BASE, ring_base);
        self.mmio_write(REG_RING_RD_COUNTER, read);
        self.mmio_write(REG_RING_SIZE, ring_size);
        self.mmio_write(REG_DESC_ENABLE, enable);
        self.mmio_write(REG_DESCRIPTOR_BASE, descriptor_base);
        self.on_queue(move |this, st: &mut QueueState<P>| {
            let mut empty = 0u32;
            let mut refused = 0u32;
            for &id in &ids {
                if this.map(st, id) != IoReturn::Success {
                    refused = refused.saturating_add(1);
                } else if st.slots.get(id.to_usize()).is_some_and(|s| s.host_only) {
                    empty = empty.saturating_add(1);
                }
            }
            log::info!(
                "IOSurface device resumed: {} surfaces, {empty} of them empty, {refused} refused",
                ids.len()
            );
        });
        // Commands written and not yet read are run now.
        if written != read {
            self.mmio_write(REG_RING_WR_COUNTER, written);
        } else {
            self.regs.ring_wr_counter.store(written, Ordering::SeqCst);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_what_is_not_a_state() {
        let words = |w: &[u64]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let good = words(&[MAGIC, 1, 2, 3, 4, 5, 1, 2, 7, 8191]);
        assert_eq!(parse(&good), Ok(([1, 2, 3, 4, 5, 1], vec![7, 8191])));
        assert!(parse(&[]).is_err());
        assert!(parse(&good[..good.len() - 1]).is_err());
        assert!(parse(&good[..good.len() - 8]).is_err());
        for (at, bad) in [
            (0, 0),
            (7, 3),
            (7, u64::MAX),
            (8, 0),
            (8, 8192),
            (9, 1 << 32),
        ] {
            let mut w = [MAGIC, 1, 2, 3, 4, 5, 1, 2, 7, 8191];
            w[at] = bad;
            assert!(parse(&words(&w)).is_err(), "word {at} = {bad}");
        }
    }
}
