import zipfile
from datetime import date

from dau_ml.data import load_drive_readings


def test_drive_readings_are_read_from_an_archive_placed_by_hand(tmp_path):
    header = "date,serial_number,model,capacity_bytes,failure,smart_5_normalized,smart_5_raw,smart_9_raw,smart_194_raw,smart_197_raw\n"
    with zipfile.ZipFile(tmp_path / "data_2013.zip", "w") as archive:
        archive.writestr("2013/2013-04-11.csv", header + "2013-04-11,B,M1,1,1,100,8,48,25,3\n")
        archive.writestr("2013/2013-04-10.csv", header + "2013-04-10,B,M1,1,0,100,0,24,24,\n2013-04-10,A,M2,1,0,100,1,7,30,0\n")
        archive.writestr("__MACOSX/2013/._2013-04-10.csv", b"\x00\x05\x16\x07")
    readings = load_drive_readings(str(tmp_path))
    assert readings.rows() == [
        ("A", date(2013, 4, 10), False, 1, 7, 30, 0),
        ("B", date(2013, 4, 10), False, 0, 24, 24, None),
        ("B", date(2013, 4, 11), True, 8, 48, 25, 3),
    ]
    assert readings.columns == ["machine", "time", "failed", "reallocated", "power_on_hours", "temperature", "pending"]
    (tmp_path / "data_2013.zip").unlink()
    assert load_drive_readings(str(tmp_path)).equals(readings)
