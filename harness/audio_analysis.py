"""Tool: classroom audio analysis. Finds speech that is much quieter than the main speaker
(typically a student asking from the back of the room) and decides, from measured signal-to-noise
ratio, whether it can be recovered by boosting or must be removed.

Fairness: the audible/inaudible decision uses ONLY acoustic level vs. room noise. It never uses ASR
confidence, which is known to be lower for some accents, so an accented student is not more likely
to be cut out."""
import numpy as np

HOP = 0.01


def to_db(rms):
    return 20 * np.log10(np.maximum(rms, 1e-6))


def noise_floor_db(db):
    return float(np.percentile(db, 10))


def span_level_db(db, start, end):
    a, b = int(start / HOP), max(int(start / HOP) + 1, int(end / HOP))
    seg = db[a:b]
    return float(np.percentile(seg, 90)) if len(seg) else -120.0


def analyze_units(units, rms, faint_drop_db=10.0, min_snr_db=10.0):
    """Annotate each unit with level_db, rel_db (vs. main speaker), snr_db and a speech class:
    main | faint_recoverable | faint_inaudible."""
    db = to_db(rms)
    floor = noise_floor_db(db)
    levels = [span_level_db(db, u["start"], u["end"]) for u in units]
    ref = float(np.median(levels)) if levels else -20.0
    for u, L in zip(units, levels):
        u["level_db"], u["rel_db"], u["snr_db"] = round(L, 1), round(L - ref, 1), round(L - floor, 1)
        if L - ref > -faint_drop_db:
            u["speech"] = "main"
        elif L - floor >= min_snr_db:
            u["speech"] = "faint_recoverable"
            u["boost_db"] = round(min(30.0, ref - L), 1)
        else:
            u["speech"] = "faint_inaudible"
    return dict(noise_floor_db=round(floor, 1), main_level_db=round(ref, 1), min_snr_db=min_snr_db,
                faint_drop_db=faint_drop_db)
