from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nios.interop import (
    InteropError,
    _find_external_eeg_file,
    _normalize_session,
    _normalize_subject,
    _normalize_task,
    _read_data,
    _read_external_data,
    _read_tsv,
    _unit_scale,
)


def test_normalize_subject_int() -> None:
    assert _normalize_subject(1) == "1"


def test_normalize_session_int() -> None:
    assert _normalize_session(2) == "2"


def test_normalize_task_empty() -> None:
    assert _normalize_task("") == "rest"
    assert _normalize_task("   ") == "rest"


def test_normalize_task_invalid() -> None:
    with pytest.raises(InteropError):
        _normalize_task("bad task!")


def test_read_tsv_empty(tmp_path: Path) -> None:
    p = tmp_path / "t.tsv"
    p.write_text("")
    with pytest.raises(InteropError, match="empty BIDS table"):
        _read_tsv(p)


def test_read_tsv_malformed(tmp_path: Path) -> None:
    p = tmp_path / "t.tsv"
    p.write_text("a\tb\nc\n")
    with pytest.raises(InteropError, match="malformed BIDS row"):
        _read_tsv(p)


def test_unit_scale() -> None:
    assert _unit_scale("uV") == 1e-6  # noqa: PLR2004
    assert _unit_scale("mV") == 1e-3  # noqa: PLR2004
    assert _unit_scale("V") == 1.0
    assert _unit_scale("") == 1.0
    assert _unit_scale("unknown") == 1.0


def test_find_external_eeg_file_none(tmp_path: Path) -> None:
    d = tmp_path / "eeg"
    d.mkdir()
    with pytest.raises(InteropError, match="no EEG data"):
        _find_external_eeg_file(d, "motorimagery")


def test_find_external_eeg_file_multiple(tmp_path: Path) -> None:
    d = tmp_path / "eeg"
    d.mkdir()
    (d / "a_eeg.npy").write_bytes(b"")
    (d / "b_eeg.npy").write_bytes(b"")
    with pytest.raises(InteropError, match="multiple EEG"):
        _find_external_eeg_file(d, None)


def test_find_external_eeg_file_task_filter(tmp_path: Path) -> None:
    d = tmp_path / "eeg"
    d.mkdir()
    (d / "sub-01_task-motorimagery_eeg.npy").write_bytes(b"")
    p = _find_external_eeg_file(d, "motorimagery")
    assert p.name.endswith(".npy")


def test_read_data_npy_bad_shape(tmp_path: Path) -> None:
    p = tmp_path / "x.npy"
    np.save(p, np.array([1.0, 2.0, 3.0]))
    with pytest.raises(InteropError, match="2D"):
        _read_data(p)


def test_read_external_data_npz_empty(tmp_path: Path) -> None:
    p = tmp_path / "x.npz"
    np.savez(p)
    with pytest.raises(InteropError, match="empty NPZ"):
        _read_external_data(p)


def test_read_external_data_npz_ok(tmp_path: Path) -> None:
    p = tmp_path / "x.npz"
    np.savez(p, data=np.ones((3, 2)))
    data, _names = _read_external_data(p)
    assert data.shape == (3, 2)


def test_read_external_data_npy_ok(tmp_path: Path) -> None:
    p = tmp_path / "x.npy"
    np.save(p, np.ones((3, 2)))
    data, names = _read_external_data(p)
    assert data.shape == (3, 2)
    assert names == []


def test_read_external_data_unknown_suffix(tmp_path: Path) -> None:
    p = tmp_path / "x.txt"
    p.write_text("1 2\n3 4\n")
    with pytest.raises(InteropError):
        _read_external_data(p)


def test_find_external_eeg_file_task_none_multiple_tasks(tmp_path: Path) -> None:
    d = tmp_path / "eeg"
    d.mkdir()
    (d / "sub-01_task-a_eeg.npy").write_bytes(b"")
    (d / "sub-01_task-b_eeg.npy").write_bytes(b"")
    with pytest.raises(InteropError, match="multiple EEG"):
        _find_external_eeg_file(d, None)

def test_read_external_data_fif(tmp_path: Path) -> None:
    import mne  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    info = mne.create_info(ch_names=["C3", "C4"], sfreq=100.0, ch_types="eeg")
    raw = mne.io.RawArray(np.ones((2, 10)), info)
    path = tmp_path / "test_eeg.fif"
    raw.save(str(path), overwrite=True)
    data, names = _read_external_data(path)
    assert data.shape == (10, 2)
    assert names == ["C3", "C4"]


def test_read_external_data_unknown_suffix_raises(tmp_path: Path) -> None:
    p = tmp_path / "x.foo"
    p.write_text("x")
    with pytest.raises(InteropError, match="unsupported EEG format"):
        _read_external_data(p)


def test_import_session_not_found(tmp_path: Path) -> None:
    root = tmp_path / "bids"
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    import numpy as np  # noqa: PLC0415

    np.save(eeg_dir / "sub-01_task-t_eeg.npy", np.ones((2, 2)))
    (eeg_dir / "sub-01_task-t_eeg.json").write_text(json.dumps({"SamplingFrequency": 10.0}))
    (eeg_dir / "sub-01_task-t_channels.tsv").write_text("name\tunits\nch0\tV\nch1\tV\n")
    with pytest.raises(InteropError, match="session"):
        from nios.interop import import_external_bids  # noqa: PLC0415

        import_external_bids(root, subject="01", session="99", task="t")


def test_import_no_eeg_data(tmp_path: Path) -> None:
    root = tmp_path / "bids"
    (root / "sub-01").mkdir(parents=True)
    with pytest.raises(InteropError, match="no EEG data"):
        from nios.interop import import_external_bids  # noqa: PLC0415

        import_external_bids(root, subject="01", task="t")


def test_import_sidecar_not_object(tmp_path: Path) -> None:
    root = tmp_path / "bids"
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    import numpy as np  # noqa: PLC0415

    np.save(eeg_dir / "sub-01_task-t_eeg.npy", np.ones((2, 2)))
    (eeg_dir / "sub-01_task-t_eeg.json").write_text(json.dumps([1, 2, 3]))
    (eeg_dir / "sub-01_task-t_channels.tsv").write_text("name\tunits\nch0\tV\nch1\tV\n")
    rec = None
    from nios.interop import import_external_bids  # noqa: PLC0415

    rec = import_external_bids(root, subject="01", task="t")
    assert rec is not None


def test_import_multiple_sessions_no_session(tmp_path: Path) -> None:
    root = tmp_path / "bids"
    for ses in ("01", "02"):
        eeg_dir = root / "sub-01" / f"ses-{ses}" / "eeg"
        eeg_dir.mkdir(parents=True)
        import numpy as np  # noqa: PLC0415

        np.save(eeg_dir / f"sub-01_ses-{ses}_task-t_eeg.npy", np.ones((2, 2)))
        (eeg_dir / f"sub-01_ses-{ses}_task-t_eeg.json").write_text(
            json.dumps({"SamplingFrequency": 10.0})
        )
        (eeg_dir / f"sub-01_ses-{ses}_task-t_channels.tsv").write_text("name\tunits\nch0\tV\nch1\tV\n")  # noqa: E501
    with pytest.raises(InteropError, match="multiple sessions"):
        from nios.interop import import_external_bids  # noqa: PLC0415

        import_external_bids(root, subject="01", task="t")


def test_read_data_npz_empty(tmp_path: Path) -> None:
    p = tmp_path / "x.npz"
    import numpy as np  # noqa: PLC0415

    np.savez(p)
    with pytest.raises(InteropError, match="empty NPZ"):
        _read_data(p)


def test_import_channel_names_from_tsv(tmp_path: Path) -> None:
    root = tmp_path / "bids"
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    import numpy as np  # noqa: PLC0415

    np.save(eeg_dir / "sub-01_task-t_eeg.npy", np.ones((2, 2)))
    (eeg_dir / "sub-01_task-t_eeg.json").write_text(json.dumps({"SamplingFrequency": 10.0}))
    (eeg_dir / "sub-01_task-t_channels.tsv").write_text("name\tunits\nEEG1\tV\nEEG2\tV\n")
    from nios.interop import import_external_bids  # noqa: PLC0415

    rec = import_external_bids(root, subject="01", task="t")
    assert rec is not None


def test_load_bids_session_bad_session(tmp_path: Path) -> None:
    from nios.interop import export_bids_session, load_bids_session  # noqa: PLC0415

    class R:
        pass

    # reuse _recording from test_interop? build minimal recording
    from nios.interop import RecorderFrame, SessionRecording  # noqa: PLC0415

    rec = SessionRecording(
        session_id="session-bids",
        sampling_rate=10.0,
        started_at=0.0,
        ended_at=1.0,
        frames=(
            RecorderFrame(timestamp=0.0, channels=[1.0, 2.0], intent="left_hand", confidence=0.5, artifact_gate=False, metadata={}),  # noqa: E501
            RecorderFrame(timestamp=0.1, channels=[3.0, 4.0], intent="right_hand", confidence=0.6, artifact_gate=False, metadata={}),  # noqa: E501
        ),
    )
    export_bids_session(rec, tmp_path, subject_id="01", session_id="01", task="t")
    with pytest.raises(InteropError, match="session"):
        load_bids_session(tmp_path, subject_id="01", session_id="99", task="t")


def test_load_bids_session_sidecar_not_object(tmp_path: Path) -> None:
    from nios.interop import (  # noqa: PLC0415  # noqa: I001
        RecorderFrame,
        SessionRecording,
        export_bids_session,
        load_bids_session,
    )

    rec = SessionRecording(
        session_id="session-bids",
        sampling_rate=10.0,
        started_at=0.0,
        ended_at=1.0,
        frames=(
            RecorderFrame(timestamp=0.0, channels=[1.0, 2.0], intent="left_hand", confidence=0.5, artifact_gate=False, metadata={}),  # noqa: E501
        ),
    )
    export = export_bids_session(rec, tmp_path, subject_id="01", session_id="01", task="t")
    export.sidecar_file.write_text("[1,2,3]")
    with pytest.raises(InteropError, match="sidecar JSON"):
        load_bids_session(tmp_path, subject_id="01", session_id="01", task="t")


def test_load_bids_session_channels_mismatch(tmp_path: Path) -> None:
    from nios.interop import (  # noqa: PLC0415  # noqa: I001
        RecorderFrame,
        SessionRecording,
        export_bids_session,
        load_bids_session,
    )

    rec = SessionRecording(
        session_id="session-bids",
        sampling_rate=10.0,
        started_at=0.0,
        ended_at=1.0,
        frames=(
            RecorderFrame(timestamp=0.0, channels=[1.0, 2.0], intent="left_hand", confidence=0.5, artifact_gate=False, metadata={}),  # noqa: E501
        ),
    )
    export = export_bids_session(rec, tmp_path, subject_id="01", session_id="01", task="t")
    export.channels_file.write_text("name\ttype\tunits\tsampling_frequency\nEEG1\tEEG\tuV\t10\n")
    with pytest.raises(InteropError, match="channels.tsv"):  # noqa: RUF043
        load_bids_session(tmp_path, subject_id="01", session_id="01", task="t")


def test_find_eeg_file_multiple(tmp_path: Path) -> None:
    from nios.interop import _find_eeg_file  # noqa: PLC0415

    d = tmp_path / "eeg"
    d.mkdir()
    (d / "a_eeg.npy").write_bytes(b"")
    (d / "b_eeg.npy").write_bytes(b"")
    with pytest.raises(InteropError, match="multiple EEG"):
        _find_eeg_file(d, None)


def test_find_eeg_file_none(tmp_path: Path) -> None:
    from nios.interop import _find_eeg_file  # noqa: PLC0415

    d = tmp_path / "eeg"
    d.mkdir()
    with pytest.raises(InteropError, match="no EEG data"):
        _find_eeg_file(d, "t")



def test_read_external_data_edf(tmp_path: Path) -> None:
    import mne  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    info = mne.create_info(ch_names=["C3", "C4"], sfreq=100.0, ch_types="eeg")
    raw = mne.io.RawArray(np.ones((2, 100)), info)
    path = tmp_path / "test.edf"
    raw.export(str(path), fmt="edf", physical_range="auto")
    data, _names = _read_external_data(path)
    assert data.shape[1] == 2  # noqa: PLR2004


def test_export_empty_recording(tmp_path: Path) -> None:
    from nios.interop import SessionRecording, export_bids_session  # noqa: PLC0415

    rec = SessionRecording(
        session_id="s",
        sampling_rate=10.0,
        started_at=0.0,
        ended_at=0.0,
        frames=(),
    )
    with pytest.raises(InteropError, match="empty recording"):
        export_bids_session(rec, tmp_path, subject_id="01", session_id="01", task="t")


def test_export_no_channels(tmp_path: Path) -> None:
    from nios.interop import RecorderFrame, SessionRecording, export_bids_session  # noqa: PLC0415

    rec = SessionRecording(
        session_id="s",
        sampling_rate=10.0,
        started_at=0.0,
        ended_at=1.0,
        frames=(RecorderFrame(timestamp=0.0, channels=[], intent="x", confidence=0.0, artifact_gate=False, metadata={}),),  # noqa: E501
    )
    with pytest.raises(InteropError, match="no channels"):
        export_bids_session(rec, tmp_path, subject_id="01", session_id="01", task="t")


def test_find_eeg_file_single(tmp_path: Path) -> None:
    from nios.interop import _find_eeg_file  # noqa: PLC0415

    d = tmp_path / "eeg"
    d.mkdir()
    (d / "sub-01_task-t_eeg.npy").write_bytes(b"")
    p = _find_eeg_file(d, "t")
    assert p.name.endswith(".npy")


def test_read_external_data_vhdr(tmp_path: Path) -> None:
    import mne  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    info = mne.create_info(ch_names=["C3", "C4"], sfreq=100.0, ch_types="eeg")
    raw = mne.io.RawArray(np.ones((2, 100)), info)
    path_vhdr = tmp_path / "test.vhdr"
    raw.export(str(path_vhdr), fmt="brainvision", overwrite=True)
    data2, _names2 = _read_external_data(path_vhdr)
    assert data2.shape[1] == 2  # noqa: PLR2004


def test_read_external_data_mne_import_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: E501
    import sys  # noqa: PLC0415

    # create a .fif file first
    import mne  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    info = mne.create_info(ch_names=["C3", "C4"], sfreq=100.0, ch_types="eeg")
    raw = mne.io.RawArray(np.ones((2, 5)), info)
    path = tmp_path / "t_eeg.fif"
    raw.save(str(path), overwrite=True)
    monkeypatch.setitem(sys.modules, "mne", None)
    with pytest.raises(InteropError, match="MNE is required"):
        _read_external_data(path)


def test_channel_names_fallback_no_tsv(tmp_path: Path) -> None:
    root = tmp_path / "bids"
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    import numpy as np  # noqa: PLC0415

    np.save(eeg_dir / "sub-01_task-t_eeg.npy", np.ones((2, 2)))
    (eeg_dir / "sub-01_task-t_eeg.json").write_text(json.dumps({"SamplingFrequency": 10.0}))
    from nios.interop import import_external_bids  # noqa: PLC0415

    rec = import_external_bids(root, subject="01", task="t")
    assert rec is not None


def test_import_single_session_no_eeg_raises(tmp_path: Path) -> None:
    root = tmp_path / "bids"
    (root / "sub-01").mkdir(parents=True)
    with pytest.raises(InteropError, match="no EEG data"):
        from nios.interop import import_external_bids  # noqa: PLC0415

        import_external_bids(root, subject="01", task="t")
