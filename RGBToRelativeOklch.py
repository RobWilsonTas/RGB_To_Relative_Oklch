"""Convert between sRGB arrays and a custom, sRGB gamut-relative OKLCH representation."""

from concurrent.futures import ThreadPoolExecutor
from operator import index

import numpy as np

__all__ = ["rgbToRelativeOklch", "relativeOklchToRgb"]

# Ottosson's linear sRGB → LMS → OKLab matrices. Restore the exact white and
# neutral row sums lost to printed precision, then invert the same matrices.
_rgbToLms = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
])
_lmsToLab = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
])
_rgbToLms[:, 1] += 1.0 - _rgbToLms.sum(axis=1)
_lmsToLab[:, 2] = np.array([1.0, 0.0, 0.0]) - _lmsToLab[:, :2].sum(axis=1)
_lmsToRgb = np.linalg.inv(_rgbToLms)
_labToLms = np.linalg.inv(_lmsToLab)
_chunkPixels = 32_768


def _decodeSrgb(encoded):
    return np.where(encoded <= 0.04045, encoded / 12.92, ((encoded + 0.055) / 1.055) ** 2.4)


_linearBytes = _decodeSrgb(np.arange(256, dtype=np.float64) / 255.0)


def _toOklab(rgb):
    """Convert a block of validated sRGB values on the 0–255 scale."""
    if rgb.dtype == np.uint8:
        linear = _linearBytes[rgb]
    else:
        linear = _decodeSrgb(rgb.astype(np.float64, copy=False) / 255.0)
    lab = np.cbrt(linear @ _rgbToLms.T) @ _lmsToLab.T
    lightnessGap = 1.0 - lab[:, 0]
    highlights = np.all(rgb > 250.0, axis=1)
    # Work with distances from white before decoding or taking cube roots.
    # Subtracting nearly equal values afterwards would erase tiny differences.
    encodedGap = (255.0 - rgb[highlights]).astype(np.float64) / (255.0 * 1.055)
    linearGap = -np.expm1(2.4 * np.log1p(-encodedGap))
    lmsGap = -np.expm1(np.log1p(-(linearGap @ _rgbToLms.T)) / 3.0)
    labGap = lmsGap @ _lmsToLab.T
    lightnessGap[highlights] = labGap[:, 0]
    lab[highlights, 0] = 1.0 - labGap[:, 0]
    lab[highlights, 1:] = -labGap[:, 1:]
    return lab, lightnessGap


def _channelChange(position, first, second, third, out=None):
    change = np.multiply(third, position, out=out)
    change += second
    change *= position
    change += first
    change *= position
    return change


def _stationaryPoints(first, second, third, low):
    """Find the two derivative roots, clipped to the part of the ray above low."""
    quadratic = 3.0 * third
    linear = 2.0 * second
    discriminant = linear * linear - 4.0 * quadratic * first
    # This form avoids subtracting nearly equal numbers for one of the roots.
    numerator = -0.5 * (linear + np.copysign(np.sqrt(np.maximum(discriminant, 0.0)), linear))
    firstRoot = np.divide(numerator, quadratic, out=np.ones_like(first), where=(discriminant >= 0) & (quadratic != 0))
    secondRoot = np.divide(first, numerator, out=np.ones_like(first), where=(discriminant >= 0) & (numerator != 0))
    return np.clip(np.minimum(firstRoot, secondRoot), low, 1.0), np.clip(np.maximum(firstRoot, secondRoot), low, 1.0)


def _outerBoundary(low, high, first, second, third, floor, ceiling):
    """Check for an in-gamut interval beyond the boundary found by bisection."""
    firstTurn, secondTurn = _stationaryPoints(first, second, third, high)
    knots = (np.broadcast_to(high, first.shape), firstTurn, secondTurn, np.ones_like(first))
    changes = tuple(_channelChange(knot, first, second, third) for knot in knots)
    canReturn = (np.minimum.reduce(changes) <= ceiling) & (np.maximum.reduce(changes) >= floor)
    possible = np.flatnonzero(np.all(canReturn, axis=0))
    if possible.size == 0:
        return low

    first, second, third = first[:, possible], second[:, possible], third[:, possible]
    floor, ceiling = floor[possible], ceiling[possible]
    farthest = low[possible]
    for interval in range(3):
        left, right = knots[interval][:, possible], knots[interval + 1][:, possible]
        leftValue, rightValue = changes[interval][:, possible], changes[interval + 1][:, possible]
        # Check the endpoints too. An extremum can touch a face without crossing it.
        for endpoint in right:
            value = _channelChange(endpoint, first, second, third)
            farthest = np.where(np.all((floor <= value) & (value <= ceiling), axis=0), np.maximum(farthest, endpoint), farthest)
        for limit, direction in ((floor, -1), (ceiling, 1)):
            channels, rays = np.nonzero((direction * (leftValue - limit) <= 0) & (direction * (rightValue - limit) > 0))
            if rays.size == 0:
                continue
            inside, outside = left[channels, rays], right[channels, rays]
            firstExit, secondExit, thirdExit = first[channels, rays], second[channels, rays], third[channels, rays]
            rayLimit = limit[rays]
            # Each segment is monotone for its channel. Refine the crossing far
            # enough to distinguish nearby crossings of different cube faces.
            for step in range(52):
                middle = (inside + outside) * 0.5
                allowed = direction * (_channelChange(middle, firstExit, secondExit, thirdExit) - rayLimit) <= 0
                inside = np.where(allowed, middle, inside)
                outside = np.where(allowed, outside, middle)
            value = _channelChange(inside, first[:, rays], second[:, rays], third[:, rays])
            # At a cube edge, two crossings can coincide to floating-point precision.
            rounding = 32.0 * np.finfo(np.float64).eps * (np.abs(first[:, rays]) + np.abs(second[:, rays]) + np.abs(third[:, rays])) * inside
            valid = np.all((floor[rays] - rounding <= value) & (value <= ceiling[rays] + rounding), axis=0)
            np.maximum.at(farthest, rays[valid], inside[valid])
    low[possible] = farthest
    return low


def _maximumChroma(lightness, lightnessGap, direction, knownChroma, iterations):
    """Find the farthest in-gamut point on each constant-lightness hue ray."""
    slopes = _labToLms[:, 1:] @ direction
    # Every in-gamut RGB has all three cube-root LMS values in [0, 1].
    scale = 1.0 / np.maximum(slopes.max(axis=0) / lightnessGap, -slopes.min(axis=0) / lightness)
    scaledSlopes = slopes * scale
    # Rescale before cubing to keep the coefficients usable near black.
    normalizer = np.maximum(lightness, np.abs(scaledSlopes).max(axis=0))
    base = lightness / normalizer
    scaledSlopes /= normalizer
    first = _lmsToRgb @ (3.0 * base**2 * scaledSlopes)
    second = _lmsToRgb @ (3.0 * base * scaledSlopes**2)
    third = _lmsToRgb @ (scaledSlopes**3)
    # Subtract the neutral value from the limits to preserve differences near
    # white. Below 1/8 the scaled ceiling still exceeds any channel change.
    floor = -(base**3)
    ceiling = lightnessGap * (1.0 + lightness + lightness**2) / np.maximum(normalizer, 0.125)**3

    # Use the source chroma when available, or start at the neutral axis.
    low = np.minimum(knownChroma / scale, 1.0)
    width = 1.0 - low
    change = np.empty_like(first)
    for step in range(iterations):
        # Keep the lower endpoint and halve the bracket width every step.
        width *= 0.5
        _channelChange(low + width, first, second, third, out=change)
        valid = np.all((floor <= change) & (change <= ceiling), axis=0)
        low += width * valid

    return _outerBoundary(low, low + width, first, second, third, floor, ceiling) * scale


def _convertRange(channels, outputPixels, start, stop, iterations):
    """Convert one range of pixels in the array's logical row-major order."""
    offset = start
    with np.nditer(channels, flags=["external_loop", "buffered", "ranged"], order="C", buffersize=_chunkPixels) as blocks:
        blocks.iterrange = (start, stop)
        for red, green, blue in blocks:
            rgb = np.column_stack((red, green, blue))
            if not (rgb.min() >= 0 and rgb.max() <= 255):
                raise ValueError("rgbArray values must be finite and in [0, 255]")
            lab, lightnessGap = _toOklab(rgb)
            lightness, axisA, axisB = lab.T
            np.clip(lightness, 0.0, 1.0, out=lightness)
            chroma = np.hypot(axisA, axisB)
            coloured = ((red != green) | (green != blue)) & (chroma > 0.0) & (lightness > 0.0) & (lightnessGap > 0.0)
            output = outputPixels[offset:offset + red.size]
            output[:, 0] = lightness
            output[:, 1:] = 0.0
            colouredChroma = chroma[coloured]
            direction = np.stack((axisA[coloured], axisB[coloured]))
            hue = np.degrees(np.arctan2(direction[1], direction[0])) % 360.0
            output[coloured, 2] = np.where(hue < 360.0, hue, 0.0)
            direction /= colouredChroma
            maximum = _maximumChroma(lightness[coloured], lightnessGap[coloured], direction, colouredChroma, iterations)
            output[coloured, 1] = np.minimum(colouredChroma / maximum, 1.0)
            offset += red.size


def rgbToRelativeOklch(rgbArray, *, iterations=28, workers=1):
    """Convert encoded sRGB on the 0–255 scale to [L, relativeC, H].

    Accept a real numeric array of shape (..., 3) with RGB on the last axis.
    Integer and fractional channel values must be finite and in [0, 255].
    Return a float64 NumPy array of the same shape. L and relativeC are in
    [0, 1], and hue is in degrees in [0, 360). Neutral colours use hue zero.

    iterations controls the number of bisection steps for the usual gamut
    boundary search and defaults to 28. workers controls how many threads
    may convert a large array at once and defaults to 1. Both must be
    positive integers.
    """
    rgbArray = np.asarray(rgbArray)
    if rgbArray.ndim == 0 or rgbArray.shape[-1] != 3:
        raise ValueError("rgbArray must have shape (..., 3) with RGB on the last axis")
    if rgbArray.dtype.kind not in "iuf":
        raise TypeError("rgbArray must contain real integer or floating-point RGB values")
    if isinstance(iterations, (bool, np.bool_)):
        raise TypeError("iterations must be an integer")
    iterations = index(iterations)
    if iterations < 1:
        raise ValueError("iterations must be positive")
    if isinstance(workers, (bool, np.bool_)):
        raise TypeError("workers must be an integer")
    workers = index(workers)
    if workers < 1:
        raise ValueError("workers must be positive")

    result = np.empty(rgbArray.shape, dtype=np.float64)
    outputPixels = result.reshape(-1, 3)
    pixelCount = len(outputPixels)
    if pixelCount == 0:
        return result

    channels = (rgbArray[..., 0], rgbArray[..., 1], rgbArray[..., 2])
    workerCount = min(workers, max(1, pixelCount // (4 * _chunkPixels)))
    if workerCount == 1:
        _convertRange(channels, outputPixels, 0, pixelCount, iterations)
    else:
        # Each worker writes its own output range, including for strided input.
        starts = [pixelCount * worker // workerCount for worker in range(workerCount + 1)]
        with ThreadPoolExecutor(max_workers=workerCount) as pool:
            jobs = [pool.submit(_convertRange, channels, outputPixels, start, stop, iterations) for start, stop in zip(starts, starts[1:])]
            for job in jobs:
                job.result()
    return result


def relativeOklchToRgb(oklchArray):
    """Convert [L, relativeC, H] to encoded sRGB as floats on the 0–255 scale.

    Accept a real numeric array of shape (..., 3). Lightness and relative
    chroma must be in [0, 1], and hue in degrees in [0, 360].
    Return an array of the same shape. Clamp negative red to zero in the blue
    gamut gap. Other out-of-range channel values can raise ValueError.
    """
    oklchArray = np.asarray(oklchArray)
    if oklchArray.ndim == 0 or oklchArray.shape[-1] != 3:
        raise ValueError("oklchArray must have shape (..., 3) with [L, relativeC, H] on the last axis")
    if oklchArray.dtype.kind not in "iuf":
        raise TypeError("oklchArray must contain real integer or floating-point values")

    result = np.empty(oklchArray.shape, dtype=np.float64)
    outputPixels = result.reshape(-1, 3)
    channels = (oklchArray[..., 0], oklchArray[..., 1], oklchArray[..., 2])
    offset = 0
    with np.nditer(channels, flags=["external_loop", "buffered", "zerosize_ok"], order="C", buffersize=_chunkPixels) as blocks:
        for lightness, relativeChroma, hue in blocks:
            if not (lightness.min() >= 0 and lightness.max() <= 1 and relativeChroma.min() >= 0 and relativeChroma.max() <= 1
                    and hue.min() >= 0 and hue.max() <= 360):
                raise ValueError("Expected finite L and relativeC in [0, 1] and hue in [0, 360]")

            lab = np.zeros((lightness.size, 3))
            lab[:, 0] = lightness
            coloured = (relativeChroma > 0.0) & (lightness > 0.0) & (lightness < 1.0)
            angle = np.radians(hue[coloured].astype(np.float64) % 360.0)
            direction = np.stack((np.cos(angle), np.sin(angle)))
            colouredLightness = lab[coloured, 0]
            maximum = _maximumChroma(colouredLightness, 1.0 - colouredLightness, direction, 0.0, 28)
            lab[coloured, 1:] = (direction * (relativeChroma[coloured] * maximum)).T

            lms = lab @ _labToLms.T
            linear = lms**3 @ _lmsToRgb.T
            linear[~coloured] = lab[~coloured, :1]**3
            # Allow negative red in the blue gap. The clip also clears small
            # round-off errors at any face of the cube.
            if linear[:, 1:].min() < -1e-7 or linear.max() > 1.0 + 1e-7:
                raise ValueError("A colour falls outside the supported sRGB gamut")
            np.clip(linear, 0.0, 1.0, out=linear)
            encoded = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)
            encoded[linear == 1.0] = 1.0
            outputPixels[offset:offset + lightness.size] = encoded * 255.0
            offset += lightness.size
    np.clip(result, 0.0, 255.0, out=result)
    return result
