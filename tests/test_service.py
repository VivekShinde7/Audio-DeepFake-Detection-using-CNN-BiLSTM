"""Upload checks shared by the REST API and the hosted Space (adfd.service)."""

import io

import numpy as np
import pytest
import soundfile as sf

from adfd import service
from adfd.inference import SR


def wav_bytes(seconds: float) -> bytes:
    t = np.arange(int(seconds * SR)) / SR
    buf = io.BytesIO()
    sf.write(buf, (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), SR, format="WAV")
    return buf.getvalue()


@pytest.mark.parametrize("name", ["a.wav", "B.MP3", "c.m4a", "d.flac", "e.ogg", "f.aac", r"C:\x\y\clip.wav"])
def test_allowed_names(name):
    assert service.check_name(name).lower().endswith(service.ALLOWED_EXTENSIONS)


@pytest.mark.parametrize("name", ["a.exe", "b.mp4", "c", "", None, "../../etc/passwd"])
def test_refused_names(name):
    with pytest.raises(service.UploadError) as e:
        service.check_name(name)
    assert e.value.status == 415


def test_path_parts_are_dropped():
    assert service.check_name("../../secret/dir/clip.wav") == "clip.wav"


def test_size_limits():
    with pytest.raises(service.UploadError) as e:
        service.check_size(0)
    assert e.value.status == 422
    with pytest.raises(service.UploadError) as e:
        service.check_size(service.MAX_BYTES + 1)
    assert e.value.status == 413
    service.check_size(service.MAX_BYTES)


def test_decode_ok_and_errors(monkeypatch):
    x = service.decode_upload(wav_bytes(1.0), "a.wav")
    assert x.dtype == np.float32 and abs(len(x) - SR) <= 1
    with pytest.raises(service.UploadError) as e:
        service.decode_upload(b"not audio at all" * 50, "a.wav")
    assert e.value.status == 415
    with pytest.raises(service.UploadError) as e:
        service.decode_upload(wav_bytes(0.1), "a.wav")
    assert e.value.status == 422
    monkeypatch.setattr(service, "MAX_SECONDS", 2.0)
    with pytest.raises(service.UploadError) as e:
        service.decode_upload(wav_bytes(3.0), "a.wav")
    assert e.value.status == 413
