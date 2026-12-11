"""Reuse decoded frames within one window; reset all prompt/tracking state."""


class WindowSessionReuse:
    def __init__(self, predictor):
        self.predictor = predictor
        self.resource = None
        self.session_id = None
        self.starts = 0
        self.resets = 0

    def handle_request(self, request):
        kind = request['type']
        if kind == 'start_session':
            resource = (request['resource_path'], request.get('offload_video_to_cpu', False),
                        request.get('offload_state_to_cpu', False))
            if resource != self.resource:
                self.close()
                result = self.predictor.handle_request(request)
                self.session_id = result['session_id']
                self.resource = resource
                self.starts += 1
            else:
                self.predictor.handle_request({'type': 'reset_session', 'session_id': self.session_id})
                self.resets += 1
            return {'session_id': self.session_id}
        if kind == 'close_session':

            return {'is_success': True}
        return self.predictor.handle_request(request)

    def handle_stream_request(self, request):
        yield from self.predictor.handle_stream_request(request)

    def close(self):
        if self.session_id is not None:
            state = self.predictor._all_inference_states[self.session_id]['state']
            images = state['input_batch'].img_batch


            images.thread.join()
            if images.exception is not None:
                raise RuntimeError('SAM window image loading failed') from images.exception
            self.predictor.handle_request({'type': 'close_session', 'session_id': self.session_id,
                                           'run_gc_collect': True})
            self.session_id = None
            self.resource = None
