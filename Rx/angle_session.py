"""Keep the Pi receiver running between SSH observers while continuous mode is on."""

import argparse
import errno
import json
import os
import select
import signal
import socket
import struct
import sys
import uuid

from Rx.angle_demo import Receiver, ServoWrites, serve
from Rx.arc_bench import PanTilt, i2c_bus
from Rx.ina219_ook_stream import JsonPipe
from common.angle_demo import ANGLE_PAYLOAD_BITS


class ReceiverEvents:
    """Retain only the latest locally applied frame for an observer that reconnects."""

    def __init__(self):
        self.output = None
        self.last = None

    def emit(self, **event):
        if event['kind'] == 'continuous_applied':
            self.last = event
        elif event['kind'] in ('continuous_started', 'continuous_stopped') or event.get('continuous_active') is False:
            self.last = None
        if self.output is not None:
            self.output.emit(**event)


class ObserverOutput(JsonPipe):
    def __init__(self, fd, receiver, events):
        super().__init__(fd)
        self.receiver = receiver
        self.events = events

    def emit(self, **event):
        if event['kind'] == 'ready':
            active = self.receiver.continuous_active
            super().emit(**event, continuous_active=active,
                         continuous_token=self.receiver.token if active else None)
            if active and self.events.last is not None and self.events.last['token'] == self.receiver.token:
                super().emit(**self.events.last, replay=True)
        else:
            super().emit(**event)


def same_user(peer):
    # Linux abstract sockets have no file permissions. Authenticate both endpoints.
    credentials = peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('3i'))
    return struct.unpack('3i', credentials)[1] == os.getuid()


def receive_sessions(listener, first_peer, receiver, events):
    def accept_observer():
        new_peer, _ = listener.accept()
        if same_user(new_peer):
            if receiver.continuous_active:
                return new_peer
            with new_peer:
                reason = dict(kind='error', message='Rx 실험용 SSH 연결이 이미 열려 있습니다.')
                try:
                    new_peer.sendall(json.dumps(reason).encode('ascii') + b'\n')
                except OSError:
                    pass
        else:
            new_peer.close()
        return None

    peer = first_peer
    try:
        while True:
            if peer is not None:
                replacement = None
                with peer:
                    if same_user(peer):
                        output = ObserverOutput(peer, receiver, events)
                        events.output = output
                        try:
                            replacement = serve(receiver, peer, output, keep_continuous=True,
                                                listener=listener, accept_observer=accept_observer)
                        except (BrokenPipeError, ConnectionResetError, BufferError):
                            pass  # An interrupted observer must not stop autonomous reception.
                        finally:
                            events.output = None
                peer = replacement
                if peer is not None:
                    continue
            if not receiver.continuous_active:
                return
            readable, _, _ = select.select([listener], [], [], receiver.wait_seconds())
            receiver.tick()
            if readable:
                peer, _ = listener.accept()
    finally:
        if peer is not None:
            peer.close()
        try:
            receiver.disarm()
        finally:
            receiver.release_servos()


def run_device(listener):
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda number, frame: sys.exit(128 + number))
    peer, _ = listener.accept()
    with peer:
        try:
            with i2c_bus(1) as bus:
                events = ReceiverEvents()
                receiver = Receiver(PanTilt(bus, ServoWrites(maxlen=2)), events.emit)
                receive_sessions(listener, peer, receiver, events)
        except (OSError, ValueError) as exc:
            if peer.fileno() >= 0:
                peer.sendall(json.dumps(dict(kind='error', message=str(exc))).encode('ascii') + b'\n')


def connect_device():
    address = f'\0dynamic-owpt-rx-angle-v1-{os.getuid()}'
    peer = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            try:
                listener.bind(address)
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                peer.settimeout(3)
                peer.connect(address)
                peer.settimeout(None)
                if not same_user(peer):
                    raise PermissionError('Rx 수신기 소유자가 현재 계정과 다릅니다.')
                return peer
            listener.listen(2)
            peer.connect(address)
            if os.fork() == 0:
                try:
                    peer.close()
                    os.setsid()
                    signal.signal(signal.SIGHUP, signal.SIG_IGN)
                    with open(os.devnull, 'r+b', buffering=0) as devnull:
                        for fd in (0, 1, 2):
                            os.dup2(devnull.fileno(), fd)
                    run_device(listener)
                finally:
                    os._exit(0)
        return peer
    except BaseException:
        peer.close()
        raise


def set_local_mode(peer, enabled):
    """Start or stop on the Pi itself even when the PC has never connected."""
    peer.settimeout(8)
    with peer.makefile('rb') as replies:
        hello = json.loads(replies.readline(4096))
        if hello.get('kind') != 'ready':
            raise OSError(hello.get('message', 'Rx 준비 응답을 확인할 수 없습니다.'))
        if enabled and hello.get('angle_payload_bits') != ANGLE_PAYLOAD_BITS:
            raise OSError('기존 각도 수신기가 실행 중입니다. --stop 후 --listen으로 다시 시작하세요.')
        if hello['continuous_active'] == enabled:
            return
        token = uuid.uuid4().hex if enabled else hello['continuous_token']
        command = 'continuous_on' if enabled else 'continuous_off'
        peer.sendall(json.dumps(dict(cmd=command, token=token)).encode('ascii') + b'\n')
        expected = 'continuous_started' if enabled else 'continuous_stopped'
        for line in replies:
            event = json.loads(line)
            if event.get('token') != token:
                continue
            if event['kind'] == expected:
                return
            if event['kind'] == 'error':
                raise OSError(event['message'])
        raise OSError('상시 수신 모드 변경 중 연결이 종료되었습니다.')


def main():
    """SSH relays commands/events. Closing it drops the observer's connection only."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--listen', action='store_true', help='start continuous reception locally and detach')
    modes.add_argument('--stop', action='store_true', help='stop continuous reception locally')
    args = parser.parse_args()
    with connect_device() as peer:
        if args.listen or args.stop:
            set_local_mode(peer, args.listen)
            print('상시 수신 중 · 8 ms/bit' if args.listen else '상시 수신 꺼짐')
            return 0
        while True:
            readable, _, _ = select.select([sys.stdin.fileno(), peer], [], [])
            if peer in readable:
                packet = peer.recv(65536)
                if not packet:
                    return 0
                sys.stdout.buffer.write(packet)
                sys.stdout.buffer.flush()
            if sys.stdin.fileno() in readable:
                packet = os.read(sys.stdin.fileno(), 4096)
                if not packet:
                    return 0
                peer.sendall(packet)


if __name__ == '__main__':
    sys.exit(main())
