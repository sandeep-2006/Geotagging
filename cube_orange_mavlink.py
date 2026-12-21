"""
Cube Orange MAVLink Telemetry Reader.

Matches the reference script's connection, dialect, and port conventions:
- MAVLINK20 = "1", DIALECT = "ardupilotmega"
- Default connection: udpin:127.0.0.1:14552 (baud=115200 for serial)
- source_system=1, source_component=191

Retrieves from Cube Orange:
- ATTITUDE (roll, pitch, yaw in degrees)
- GLOBAL_POSITION_INT (lat, lon in degrees, relative_alt as altitude_agl in meters)
"""

import argparse
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil

DIALECT = "ardupilotmega"


@dataclass
class TelemetryState:
    connected: bool = False
    lat_deg: float = 0.0
    lon_deg: float = 0.0
    altitude_agl: float = 0.0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    has_gps: bool = False
    has_attitude: bool = False
    last_heartbeat: float = 0.0
    last_update: float = 0.0
    attitude_timestamp: float = 0.0
    gps_timestamp: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class CubeOrangeMavlinkReader:
    def __init__(
        self,
        connection_str: str = "udpin:127.0.0.1:14552",
        baud: int = 115200,
        source_system: int = 1,
        source_component: int = 191,
    ):
        self.conn_str = connection_str
        self.master = mavutil.mavlink_connection(
            connection_str,
            baud=baud,
            source_system=source_system,
            source_component=source_component,
            dialect=DIALECT,
        )
        self.state = TelemetryState()
        self._mav_lock = threading.Lock()
        self._target_sys = 1
        self._target_comp = 1
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def set_message_interval(self, msg_id: int, rate_hz: float) -> None:
        interval_us = int(1e6 / rate_hz) if rate_hz > 0 else -1
        with self._mav_lock:
            self.master.mav.command_long_send(
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                0,
                msg_id,
                interval_us,
                0, 0, 0, 0, 0,
            )

    def request_streams(self) -> None:
        """Request ATTITUDE and GLOBAL_POSITION_INT from Cube Orange."""
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, 20.0)
        self.set_message_interval(mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 10.0)
        # Legacy fallback for ArduPilot links relying on stream rate requests
        with self._mav_lock:
            self.master.mav.request_data_stream_send(
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_DATA_STREAM_POSITION,
                10,
                1,
            )
            self.master.mav.request_data_stream_send(
                self._target_sys,
                self._target_comp,
                mavutil.mavlink.MAV_DATA_STREAM_EXTRA1,  # ATTITUDE
                20,
                1,
            )

    def wait_heartbeat(self, timeout: float = 30.0) -> bool:
        print(f"[mav] Waiting for Cube Orange heartbeat on {self.conn_str} ...")
        deadline = time.time() + timeout
        while time.time() < deadline:
            hb = self.master.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if hb is None or hb.get_type() != "HEARTBEAT":
                continue
            is_autopilot = (
                hb.get_srcComponent() == mavutil.mavlink.MAV_COMP_ID_AUTOPILOT1
                and getattr(hb, "autopilot", mavutil.mavlink.MAV_AUTOPILOT_INVALID)
                != mavutil.mavlink.MAV_AUTOPILOT_INVALID
                and getattr(hb, "type", None)
                not in (
                    mavutil.mavlink.MAV_TYPE_GCS,
                    mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                )
            )
            if is_autopilot:
                self._target_sys = hb.get_srcSystem() or 1
                self._target_comp = hb.get_srcComponent() or 1
                self.master.target_system = self._target_sys
                self.master.target_component = self._target_comp
                with self.state._lock:
                    self.state.connected = True
                    self.state.last_heartbeat = time.time()
                print(
                    f"[mav] Connected to Cube Orange (sys={self._target_sys}, comp={self._target_comp})"
                )
                self.request_streams()
                return True
        return False

    def start(self, timeout: float = 30.0) -> bool:
        if not self.wait_heartbeat(timeout=timeout):
            return False
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def _loop(self) -> None:
        while self._running:
            drained = 0
            try:
                while self._running and drained < 64:
                    with self._mav_lock:
                        msg = self.master.recv_match(blocking=False)
                    if msg is None:
                        break
                    drained += 1
                    if msg.get_type() == "BAD_DATA":
                        continue

                    src_sys = msg.get_srcSystem()
                    src_comp = msg.get_srcComponent()
                    is_vehicle = (
                        src_sys == self._target_sys
                        and (src_comp == self._target_comp or src_comp == 1)
                        and getattr(msg, "type", None) != mavutil.mavlink.MAV_TYPE_GCS
                    )
                    if not is_vehicle:
                        continue

                    mtype = msg.get_type()
                    now = time.time()
                    with self.state._lock:
                        if mtype == "HEARTBEAT":
                            self.state.last_heartbeat = now
                        elif mtype == "ATTITUDE":
                            self.state.roll_deg = math.degrees(msg.roll)
                            self.state.pitch_deg = math.degrees(msg.pitch)
                            self.state.yaw_deg = math.degrees(msg.yaw)
                            self.state.has_attitude = True
                            self.state.attitude_timestamp = now
                            self.state.last_update = now
                        elif mtype == "GLOBAL_POSITION_INT":
                            self.state.lat_deg = msg.lat / 1e7
                            self.state.lon_deg = msg.lon / 1e7
                            self.state.altitude_agl = msg.relative_alt / 1000.0
                            self.state.has_gps = True
                            self.state.gps_timestamp = now
                            self.state.last_update = now
            except Exception as exc:
                if self._running:
                    print(f"[mav-err] {type(exc).__name__}: {exc}")
                time.sleep(0.05)
                continue

            if drained == 0:
                time.sleep(0.01)

    def get_state(self) -> TelemetryState:
        with self.state._lock:
            return TelemetryState(
                connected=self.state.connected,
                lat_deg=self.state.lat_deg,
                lon_deg=self.state.lon_deg,
                altitude_agl=self.state.altitude_agl,
                roll_deg=self.state.roll_deg,
                pitch_deg=self.state.pitch_deg,
                yaw_deg=self.state.yaw_deg,
                has_gps=self.state.has_gps,
                has_attitude=self.state.has_attitude,
                last_heartbeat=self.state.last_heartbeat,
                last_update=self.state.last_update,
                attitude_timestamp=self.state.attitude_timestamp,
                gps_timestamp=self.state.gps_timestamp,
            )

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        with self._mav_lock:
            try:
                self.master.close()
            except Exception:
                pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrieve attitude, altitude, and GPS from Cube Orange")
    parser.add_argument("--conn", default="udpin:127.0.0.1:14552", help="MAVLink connection string")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baudrate if using USB/UART")
    parser.add_argument("--source-comp", type=int, default=191, help="MAVLink source component ID")
    args = parser.parse_args()

    reader = CubeOrangeMavlinkReader(
        connection_str=args.conn,
        baud=args.baud,
        source_component=args.source_comp,
    )
    if not reader.start(timeout=30.0):
        print("[error] No heartbeat from Cube Orange.")
        raise SystemExit(1)

    try:
        while True:
            t = reader.get_state()
            print(
                f"GPS=({t.lat_deg:.7f}, {t.lon_deg:.7f}) | "
                f"ALT_AGL={t.altitude_agl:.2f}m | "
                f"ATT=(roll={t.roll_deg:+.2f}, pitch={t.pitch_deg:+.2f}, yaw={t.yaw_deg:+.2f})"
            )
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[mav] Stopping...")
    finally:
        reader.stop()
