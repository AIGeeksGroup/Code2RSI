from fractions import Fraction

PREFIX_SECONDS = 6.7
OUTPUT_FPS = 24
MAX_VIDEO_FRAMES = 161
PREFIX_SCOPE = 'first_6p7_seconds'


def prefix_frames(fps, available):
    return min(available, int(Fraction(str(PREFIX_SECONDS)) * Fraction(str(fps))))


def output_frames(source_frames, source_fps, fps=OUTPUT_FPS):
    value = Fraction(source_frames) * Fraction(str(fps)) / Fraction(str(source_fps))
    return -(-value.numerator // value.denominator)
