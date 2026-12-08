"""
00_sensor_connection.py
=======================
BLE helper functions for the HomeMotion project (Movesense IMU sensors).

Contents
--------
1. scan_for_movesense()            -> find nearby Movesense sensors
2. connect_and_listen_5s()         -> short connection test (5 seconds)
3. connect_and_listen_continuous() -> long-term stability test
4. main()                          -> scan + run one of the two tests on N sensors in parallel
5. record_imu()                    -> record accelerometer + gyroscope of N sensors into ONE clean CSV

Designed to be imported from a Jupyter notebook (top-level `await` works there).
"""

import asyncio
import csv
import struct
import time
from datetime import datetime
from pathlib import Path

from bleak import BleakScanner, BleakClient


# ---------------------------------------------------------------------------
# Movesense protocol constants (GSP = "Generic Sensor Protocol" over BLE)
# ---------------------------------------------------------------------------

# Different Movesense firmware generations expose the data channel under
# different UUIDs. Each entry is (write_uuid, notify_uuid):
#   - we WRITE commands (subscribe / unsubscribe) to the first one ...
#   - ... and RECEIVE the data as notifications on the second one.
GSP_UUID_SETS = [
    # Documented Movesense GATT SensorData service (34802252-...). Present on
    # firmware 2.3.x. Listed FIRST so it wins if a sensor offers both sets.
    ("34800001-7185-4d5d-b431-630e7050e8f0", "34800002-7185-4d5d-b431-630e7050e8f0"),
    # Vendor-specific service (0000fdf3-...) seen on our old 2.1.3 sensors.
    # It did not answer our subscribe command, so it is only a last fallback.
    ("6b200001-ff4e-4979-8186-fb7ba486fcd7", "6b200002-ff4e-4979-8186-fb7ba486fcd7"),
]


def _find_gsp_characteristics(client):
    """Return the (write_uuid, notify_uuid) pair this sensor actually offers."""
    for write_uuid, notify_uuid in GSP_UUID_SETS:
        if client.services.get_characteristic(write_uuid) and \
           client.services.get_characteristic(notify_uuid):
            return write_uuid, notify_uuid
    raise RuntimeError(
        "No known Movesense data characteristics found. "
        "Run inspect_services() to see what this sensor offers."
    )

CMD_SUBSCRIBE = 1    # first byte of a "start streaming" command
CMD_UNSUBSCRIBE = 2  # first byte of a "stop streaming" command
RESP_DATA = 2        # first byte of an incoming data packet
RESP_DATA_PART2 = 3  # continuation of a data packet that did not fit into one BLE packet

# The IMU can only run at these discrete rates (Hz). Anything else is rejected
# by the sensor firmware, so we validate the rate before connecting.
SUPPORTED_RATES_HZ = (13, 26, 52, 104, 208, 416, 833, 1666)

# Column layout of the output CSV
CSV_HEADER = [
    "sensor_name",
    "pc_timestamp",         # PC clock when the packet arrived (ISO format)
    "sensor_timestamp_ms",  # sensor-internal clock (ms since sensor boot)
    "acc_x", "acc_y", "acc_z",   # accelerometer [m/s^2]
    "gyro_x", "gyro_y", "gyro_z",  # gyroscope [deg/s]
]


# ---------------------------------------------------------------------------
# 1. Scanning
# ---------------------------------------------------------------------------

async def scan_for_movesense():
    """Scan the surroundings for Movesense sensors."""
    print("Scanning for Bluetooth devices...")
    devices = await BleakScanner.discover()

    movesense_devices = []
    for d in devices:
        if d.name and "Movesense" in d.name:
            movesense_devices.append(d)
            print(f"Found: {d.name} -> ID/Address: {d.address}")

    return movesense_devices


# ---------------------------------------------------------------------------
# 2. Short connection test (5 s)
# ---------------------------------------------------------------------------

async def connect_and_listen_5s(address, name):
    """Connect to a sensor, hold the connection for 5 seconds, disconnect."""
    print(f"[{name}] Connecting to {address}...")

    try:
        async with BleakClient(address) as client:
            print(
                f"[{name}] Connected successfully! "
                f"Status: {client.is_connected}"
            )

            # Simulate an active connection for five seconds
            await asyncio.sleep(5)

    except Exception as e:
        print(f"[{name}] Connection error: {e}")

    print(f"[{name}] Disconnected.")


# ---------------------------------------------------------------------------
# 3. Long-term stability test
# ---------------------------------------------------------------------------

async def connect_and_listen_continuous(address, name, duration_s=None):
    """Long-term test: keep the connection open to check BLE stability.

    Parameters
    ----------
    address : str
        BLE address / macOS UUID of the sensor.
    name : str
        Label used in the log output.
    duration_s : float | None
        Stop automatically after this many seconds.
        None = run until the cell/script is interrupted manually
        (stop button in Jupyter, or Ctrl+C in a terminal).
    """
    print(f"[{name}] Starting long-term test: connecting to {address}...")

    start = time.monotonic()

    try:
        async with BleakClient(address) as client:
            print(f"[{name}] Connected! Status: {client.is_connected}.")
            if duration_s is None:
                print(f"[{name}] Running until interrupted manually.")
            else:
                print(f"[{name}] Running for {duration_s} s.")

            # Loop that stays alive while the connection is up.
            while client.is_connected:
                if duration_s is not None and time.monotonic() - start >= duration_s:
                    break
                await asyncio.sleep(1)

            if not client.is_connected:
                elapsed = time.monotonic() - start
                print(f"[{name}] CONNECTION LOST after {elapsed:.1f} s!")

    except asyncio.CancelledError:
        # Raised when asyncio.gather() / the event loop is stopped from outside
        print(f"[{name}] Long-term test was cancelled.")
    except Exception as e:
        print(f"[{name}] Unexpected connection drop during long-term test: {e}")

    elapsed = time.monotonic() - start
    print(f"[{name}] Disconnected after {elapsed:.1f} s.")


# ---------------------------------------------------------------------------
# 4. Main entry point for the connection tests
# ---------------------------------------------------------------------------

async def main(num_sensors=2, continuous=False, duration_s=None):
    """Scan for sensors and connect to `num_sensors` of them in parallel.

    Parameters
    ----------
    num_sensors : int
        How many sensors to connect to.
    continuous : bool
        False -> short 5 s test, True -> long-term stability test.
    duration_s : float | None
        Only used if continuous=True (None = until interrupted manually).
    """
    devices = await scan_for_movesense()

    if len(devices) < num_sensors:
        print(
            f"\nWarning: Found only {len(devices)} Movesense sensor(s), "
            f"but {num_sensors} requested. Please turn on all sensors!"
        )
        return

    print(f"\nConnecting to {num_sensors} sensor(s) in parallel...\n")

    try:
        if continuous:
            tasks = [
                connect_and_listen_continuous(
                    devices[i].address, f"Sensor {i + 1}", duration_s
                )
                for i in range(num_sensors)
            ]
        else:
            tasks = [
                connect_and_listen_5s(devices[i].address, f"Sensor {i + 1}")
                for i in range(num_sensors)
            ]
        await asyncio.gather(*tasks)
    except KeyboardInterrupt:
        print("\nMeasurement interrupted by user (Ctrl+C).")

    print("\nTest completed successfully!")
    return [d.name for d in devices[:num_sensors]]


# ---------------------------------------------------------------------------
# 4b. Diagnostics: which BLE services/characteristics does a sensor expose?
# ---------------------------------------------------------------------------

async def inspect_services(address):
    """Connect to ONE sensor and print every BLE service + characteristic.

    Useful to find out which UUIDs the sensor firmware really offers, e.g. when
    record_imu() reports "Characteristic ... was not found".
    """
    async with BleakClient(address) as client:
        print(f"Connected: {client.is_connected}\n")
        for service in client.services:
            print(f"Service  {service.uuid}  ({service.description})")
            for char in service.characteristics:
                print(f"    Char {char.uuid}  properties={char.properties}")


async def debug_raw_packets(address, sampling_rate_hz=104, seconds=3, path_template="/Meas/IMU6/{rate}"):
    """Subscribe to the IMU on ONE sensor and print the RAW bytes we get back.

    Use this when record_imu() connects fine but records 0 samples. The first
    packet is usually the sensor's answer to our subscribe command (it contains
    a status code); if it is an error, the following packets will not be data.
    """
    packets = []

    def on_packet(_char, data: bytearray):
        packets.append(bytes(data))

    async with BleakClient(address) as client:
        write_uuid, notify_uuid = _find_gsp_characteristics(client)
        print(f"Using write={write_uuid}\n      notify={notify_uuid}\n")

        await client.start_notify(notify_uuid, on_packet)

        path = path_template.format(rate=sampling_rate_hz)
        cmd = bytes([CMD_SUBSCRIBE, 1]) + path.encode("ascii")
        print(f"Sending subscribe command for path '{path}':\n  {cmd.hex(' ')}\n")
        await client.write_gatt_char(write_uuid, cmd, response=True)

        await asyncio.sleep(seconds)

        await client.write_gatt_char(write_uuid, bytes([CMD_UNSUBSCRIBE, 1]), response=True)
        await client.stop_notify(notify_uuid)

    print(f"Received {len(packets)} packet(s) in {seconds} s.")
    for i, p in enumerate(packets[:10]):
        print(f"  #{i}: len={len(p)}  {p.hex(' ')}")
    return packets


# ---------------------------------------------------------------------------
# 5. IMU recording (accelerometer + gyroscope -> CSV)
# ---------------------------------------------------------------------------

def _make_notification_handler(sensor_name, ref_id, sampling_rate_hz, writer, counter):
    """Create the callback that is called for EVERY incoming BLE data packet.

    One IMU "message" contains several samples (the sensor batches them to
    save energy). Layout of a message (little-endian):

        bytes 0-3   : uint32 timestamp of the FIRST sample (ms)
        then        : N x 3 float32 accelerometer values (x,y,z per sample)
                      followed by
                      N x 3 float32 gyroscope values     (x,y,z per sample)

    N is derived from the message length, so we do not hard-code it.

    IMPORTANT - fragmentation: a message is often LARGER than one BLE packet
    (MTU). The sensor then splits it:

        packet type 2 (DATA)       : [2, ref] + first part of the message
        packet type 3 (DATA_PART2) : [3, ref] + rest of the message

    We therefore collect the parts of one message in a buffer and only decode
    it once the NEXT type-2 packet arrives (= the previous message is complete)
    or when flush() is called at the end of the recording.

    Returns
    -------
    (handler, flush) : the BLE callback and a function that decodes whatever
                       is still sitting in the buffer.
    """
    state = {"buf": None, "pc_time": None}
    sample_size = 6 * 4  # 3 acc + 3 gyro float32 values per sample = 24 bytes

    def decode_buffer():
        buf = state["buf"]
        state["buf"] = None
        if buf is None or len(buf) < 4 + sample_size:
            return

        payload_len = len(buf) - 4
        if payload_len % sample_size != 0:
            # Message is incomplete/unexpected -> skip it instead of writing garbage
            counter["_skipped_messages"] = counter.get("_skipped_messages", 0) + 1
            return

        first_sensor_ts = struct.unpack_from("<I", buf, 0)[0]
        n_samples = payload_len // sample_size
        values = struct.unpack_from(f"<{n_samples * 6}f", buf, 4)

        acc = values[: 3 * n_samples]                    # block 1: accelerometer
        gyro = values[3 * n_samples: 6 * n_samples]      # block 2: gyroscope

        pc_time = state["pc_time"].isoformat(timespec="milliseconds")
        sample_period_ms = 1000.0 / sampling_rate_hz
        for i in range(n_samples):
            writer.writerow([
                sensor_name,
                pc_time,
                round(first_sensor_ts + i * sample_period_ms, 3),
                acc[3 * i], acc[3 * i + 1], acc[3 * i + 2],
                gyro[3 * i], gyro[3 * i + 1], gyro[3 * i + 2],
            ])
            counter[sensor_name] += 1

    def handler(_characteristic, data: bytearray):
        if len(data) < 2 or data[1] != ref_id:
            return  # not our subscription

        if data[0] == RESP_DATA:
            decode_buffer()                      # previous message is complete now
            state["buf"] = bytearray(data[2:])   # start a new message
            state["pc_time"] = datetime.now()    # arrival time on the PC
        elif data[0] == RESP_DATA_PART2 and state["buf"] is not None:
            state["buf"].extend(data[2:])        # continuation of the current message

    return handler, decode_buffer


async def _record_one_sensor(device, ref_id, sampling_rate_hz, duration_s, writer, counter):
    """Connect to one sensor, stream IMU data for `duration_s`, then clean up."""
    name = device.name
    counter[name] = 0
    flush = None
    print(f"[{name}] Connecting...")

    try:
        async with BleakClient(device.address) as client:
            print(f"[{name}] Connected. Starting IMU stream at {sampling_rate_hz} Hz...")

            # 0) Find out which UUIDs this sensor's firmware uses
            write_uuid, notify_uuid = _find_gsp_characteristics(client)

            # 1) Register our callback for incoming data
            handler, flush = _make_notification_handler(
                name, ref_id, sampling_rate_hz, writer, counter
            )
            await client.start_notify(notify_uuid, handler)

            # 2) Tell the sensor to start streaming combined acc + gyro (IMU6)
            path = f"/Meas/IMU6/{sampling_rate_hz}"
            subscribe_cmd = bytes([CMD_SUBSCRIBE, ref_id]) + path.encode("ascii")
            await client.write_gatt_char(write_uuid, subscribe_cmd, response=True)

            # 3) Let the data flow in (the callback does all the work)
            await asyncio.sleep(duration_s)

            # 4) Stop the stream cleanly before disconnecting
            await client.write_gatt_char(
                write_uuid, bytes([CMD_UNSUBSCRIBE, ref_id]), response=True
            )
            await client.stop_notify(notify_uuid)

    except asyncio.CancelledError:
        print(f"[{name}] Recording cancelled (data recorded so far is kept).")
    except Exception as e:
        print(f"[{name}] Error during recording: {e}")

    # Decode the last message that may still be waiting in the buffer
    if flush is not None:
        flush()

    print(f"[{name}] Done. {counter[name]} samples recorded.")


async def record_imu(
    num_sensors=2,
    duration_s=30,
    sampling_rate_hz=104,
    output_dir="data",
    filename=None,
    sensor_names=None,
):
    """Record accelerometer + gyroscope of several sensors into ONE CSV file.

    Parameters
    ----------
    num_sensors : int
        Number of sensors to record from (all connected in parallel).
    duration_s : float
        Recording length in seconds.
    sampling_rate_hz : int
        IMU sampling rate. MUST be one of SUPPORTED_RATES_HZ
        (13, 26, 52, 104, 208, 416, 833, 1666).
    output_dir : str | Path
        Folder for the CSV (created if missing).
    filename : str | None
        CSV file name. Default: imu_<date>_<time>_<rate>Hz.csv
    sensor_names : list[str] | None
        Optionally record ONLY from specific sensors. Each entry is matched as
        a substring of the sensor name, so the serial number or its last digits
        are enough, e.g. ["1084"] or ["213830001084", "223130000574"].
        If given, `num_sensors` is ignored.

    Returns
    -------
    Path | None
        Path of the written CSV file (None if not enough sensors were found).
    """
    # Validate the rate up front - the sensor would silently refuse otherwise
    if sampling_rate_hz not in SUPPORTED_RATES_HZ:
        raise ValueError(
            f"Sampling rate {sampling_rate_hz} Hz is not supported by the Movesense IMU. "
            f"Choose one of: {SUPPORTED_RATES_HZ}"
        )

    devices = await scan_for_movesense()

    if sensor_names:
        # Pick the requested sensors by (part of) their name
        selected = [d for d in devices if any(s in d.name for s in sensor_names)]
        if len(selected) < len(sensor_names):
            print(
                f"\nWarning: requested {sensor_names}, but only found "
                f"{[d.name for d in selected]}. Is every sensor switched on?"
            )
            return None
        devices = selected
        num_sensors = len(devices)
    else:
        if len(devices) < num_sensors:
            print(
                f"\nWarning: Found only {len(devices)} Movesense sensor(s), "
                f"but {num_sensors} requested. Please turn on all sensors!"
            )
            return None
        devices = devices[:num_sensors]

    # Prepare the output file
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if filename is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"imu_{stamp}_{sampling_rate_hz}Hz.csv"
    csv_path = output_dir / filename

    counter = {}  # samples recorded per sensor (filled by the callbacks)

    print(f"\nRecording {duration_s} s at {sampling_rate_hz} Hz from {num_sensors} sensor(s)...\n")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)

        # asyncio is single-threaded, so all sensors can safely share one writer
        await asyncio.gather(*[
            _record_one_sensor(
                dev, ref_id=i + 1, sampling_rate_hz=sampling_rate_hz,
                duration_s=duration_s, writer=writer, counter=counter,
            )
            for i, dev in enumerate(devices)
        ])

    print(f"\nSaved to: {csv_path}")
    return csv_path


if __name__ == "__main__":
    print("This module is meant to be imported from a Jupyter notebook.")
