import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.analysis.export_astribot_camera_calibration import parse_response


SDK = Path('/data/user/mask3dimagewam/sdk_audit_20260906_OEy4w5/astribot_sdk')


def sdk_method(filename, class_name, method_name, namespace):
    path = SDK / 'core/astribot_api' / filename
    if not path.exists():
        pytest.skip('Downloaded SDK audit extraction not available')
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name == class_name)
    method = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name == method_name)

    exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),namespace)
    return namespace[method_name]


def test_actual_sdk_camera_dispatch():
    method = sdk_method('astribot_client.py','Astribot','get_cameras_calibration_parameter',{})
    interface = Mock()
    marker = {'offline_test_fixture': True}
    interface.get_sensor_calibration_parameter.return_value = marker
    assert method(SimpleNamespace(astribot_interface=interface)) is marker
    interface.get_sensor_calibration_parameter.assert_called_once_with('camera')


@pytest.mark.parametrize('mode', ['success','invalid_json','service_failure','timeout'])
def test_actual_sdk_service_method_offline(mode):
    ros = Mock()
    ros.ROSException = type('ROSException',(Exception,),{})
    ros.ServiceException = type('ServiceException',(Exception,),{})
    fixture = {'camera':{'head_rgbd':{'offline_test_fixture':True}}}
    response = SimpleNamespace(success=mode!='service_failure',
                               message='invalid' if mode=='invalid_json' else json.dumps(fixture))
    ros.ServiceProxy.return_value.return_value = response
    if mode == 'timeout':
        ros.wait_for_service.side_effect = ros.ROSException('offline timeout fixture')
    namespace = dict(rospy=ros,json=json,Trigger=object,TriggerRequest=object)
    method = sdk_method('astribot_interface.py','AstribotInterface','get_sensor_calibration_parameter',namespace)
    result = method(None,'camera')
    assert result == (fixture['camera'] if mode=='success' else None)
    ros.wait_for_service.assert_called_once_with('/astribot_sensor_calib_info_server',timeout=1.0)


@pytest.mark.parametrize('success,message',[(False,'failed'),(True,'bad JSON'),(True,'{}'),(True,'{"camera":{}}')])
def test_export_rejects_missing_calibration(success,message):
    with pytest.raises((RuntimeError,ValueError)):
        parse_response(success,message)


def test_export_preserves_raw_response():
    raw = {'camera':{'head_rgbd':{'offline_test_fixture':True}},'version':'fixture'}
    assert parse_response(True,json.dumps(raw)) == raw
