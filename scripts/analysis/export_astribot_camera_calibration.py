"""Read Astribot's calibration service without constructing/control-initializing SDK."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


def parse_response(success, message):
    if not success:
        raise RuntimeError(f'Calibration service failed: {message}')
    data = json.loads(message)
    if not isinstance(data, dict) or not isinstance(data.get('camera'), dict):
        raise ValueError('Response must contain a camera dictionary; no calibration exported.')
    if not data['camera']:
        raise ValueError('Camera calibration dictionary is empty.')
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    import rospy
    from std_srvs.srv import Trigger, TriggerRequest
    rospy.init_node('export_astribot_camera_calibration', anonymous=True, disable_signals=True)
    service = '/astribot_sensor_calib_info_server'
    rospy.wait_for_service(service, timeout=10.0)
    response = rospy.ServiceProxy(service, Trigger)(TriggerRequest())
    raw = parse_response(response.success, response.message)
    report = dict(exported_at_utc=datetime.now(timezone.utc).isoformat(), service=service,
                  raw_response=raw, frame_conventions_verified=False, training_admission='pending_validation')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    print('Exported camera keys:', ', '.join(raw['camera']))
    print('Saved:', args.output)
    print('Still verify parent frame, transform direction, units, image resolution and rig applicability.')


if __name__ == '__main__':
    main()
