"""Host frontend geometry, shared by preprocessing and the lightweight proxy."""

from fractions import Fraction

SAMPLE_RATE = 16000
HOP = 160
FFT_SIZE = 512


def window_samples(seconds):
    if type(seconds) not in (int, float) or not FFT_SIZE / SAMPLE_RATE <= seconds <= 4:
        raise ValueError("L_s must be between 0.032 and 4 seconds")
    count = Fraction(str(seconds)) * SAMPLE_RATE
    if count.denominator != 1:
        raise ValueError("L_s must give an exact integer sample count at 16000 Hz")
    return int(count)


def validate_stride(seconds):
    if type(seconds) not in (int, float) or not 1 / SAMPLE_RATE <= seconds <= 60:
        raise ValueError("S_s must be between 0.0000625 and 60 seconds")


def frame_count(samples):
    # Centered STFT pads FFT_SIZE // 2 samples on either side.
    return 1 + (samples + 2 * (FFT_SIZE // 2) - FFT_SIZE) // HOP
