from scripts.mask.astribot_reuse_session import WindowSessionReuse
from types import SimpleNamespace


class FakePredictor:
    def __init__(self):
        self.calls=[]
        self._all_inference_states={}
        self.joins=0

    def handle_request(self, request):
        self.calls.append(dict(request))
        sid='sid'+str(len(self.calls))
        if request['type']=='start_session':
            self._all_inference_states[sid]={'state':{'input_batch':SimpleNamespace(
                img_batch=SimpleNamespace(thread=SimpleNamespace(join=self.join),exception=None))}}
        return {'session_id':sid}

    def join(self):self.joins+=1

    def handle_stream_request(self, request):
        yield request


def test_reset_reuses_only_same_window_and_releases_final_session():
    backend=FakePredictor();reuse=WindowSessionReuse(backend)
    request={'type':'start_session','resource_path':'a','offload_video_to_cpu':True}
    first=reuse.handle_request(request)
    reuse.handle_request({'type':'close_session',**first})
    assert reuse.handle_request(request)==first
    assert [r['type'] for r in backend.calls]==['start_session','reset_session']
    reuse.handle_request({**request,'resource_path':'b'})
    reuse.close();reuse.close()
    assert [r['type'] for r in backend.calls]==['start_session','reset_session','close_session','start_session','close_session']
    assert reuse.session_id is None
    assert backend.joins==2


def test_prompt_and_stream_requests_unchanged():
    backend=FakePredictor();reuse=WindowSessionReuse(backend)
    request={'type':'add_prompt','session_id':'s','text':'test tubes','frame_index':32}
    reuse.handle_request(request)
    assert backend.calls[-1]==request
    stream={'type':'propagate_in_video','session_id':'s','propagation_direction':'backward'}
    assert list(reuse.handle_stream_request(stream))==[stream]
