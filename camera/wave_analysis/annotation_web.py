"""Browser review of offline trial frames, sharing the existing geometry routines."""
from functools import lru_cache

import cv2
from flask import Flask, Response, jsonify, render_template, request

from camera.common.correspondence_guide import predict_correspondence
from .annotations import AnnotationStore, RevisionConflict, WAVE_FEATURES, validate_document
from .config import load_config
from .profiles import build_profiles
from .reports import json_text
from .session_io import WaveSession
from .stereo import reconstruct_document
from .wave_features import measure_landmarks


def create_app(session_path, output_dir, config_path=None):
    """Create an offline annotation app bound to one immutable trial snapshot."""
    session = WaveSession(session_path)
    config = None if config_path is None else load_config(config_path, session.cal.hashes)
    store = AnnotationStore(session, output_dir)
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024

    def response(value):
        return Response(json_text(value), mimetype='application/json')

    @app.errorhandler(ValueError)
    def invalid(exc):
        return jsonify(error=str(exc)), 409 if isinstance(exc, RevisionConflict) else 400

    @app.errorhandler(OSError)
    def io_error(exc):
        return jsonify(error=str(exc)), 500

    @app.get('/')
    def index():
        return render_template('annotate.html', wave_features=WAVE_FEATURES)

    @app.get('/api/session')
    def metadata():
        return response(dict(source_session=str(session.path), output_dir=str(store.path),
            calibration=session.calibration_audit(),
            pairs=[session.pair_info(i) for i in range(len(session.pairs))]))

    @app.route('/api/pairs/<int:index>', methods=['GET', 'POST'])
    def pair(index):
        wave_number = store.wave_number(index)
        if request.method == 'GET':
            document = store.load(index)
        else:
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                raise ValueError('Expected a JSON annotation document')
            document = store.save(index, data, data.get('revision'))
        geometry = reconstruct_document(document, session, include_previews=True)
        editor_document = dict(document, points=[
            dict(point, status=observation['status'])
            for point, observation in zip(document['points'], geometry)
        ])
        result = dict(document=editor_document, geometry=geometry, wave_number=wave_number)
        if config is not None and config['wave_measurement'] == 'landmarks':
            profiles, _ = build_profiles([dict(annotations=document, reconstructed=geometry)], config)
            result['landmark_preview'] = dict(mean_water_z_mm=config['mean_water_z_mm'],
                waves=measure_landmarks(profiles[0]['points'], config))
        return response(result)

    @lru_cache(maxsize=8)
    def encoded_frame(camera, frame_index):
        frame = session.frame(camera, frame_index)
        ok, data = cv2.imencode('.png', frame)
        if not ok:
            raise ValueError('Could not encode source image')
        return data.tobytes()

    @app.get('/images/<camera>/<int:frame_index>')
    def image(camera, frame_index):
        return Response(encoded_frame(camera, frame_index), mimetype='image/png')

    @app.post('/api/geometry')
    def geometry():
        return response(reconstruct_document(request.get_json(silent=True), session, include_previews=True))

    @app.post('/api/guide')
    def guide():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValueError('Expected source_camera and source_px')
        session.assert_calibration_current()
        return response(predict_correspondence(session.cal, data.get('source_camera'), data.get('source_px')))

    @app.post('/api/suggest/<int:index>')
    def suggest(index):
        from .suggestions import suggest_document
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValueError('Expected document and band_px')
        document = data.get('document')
        validate_document(document, session)
        session.assert_calibration_current()
        info = session.pair_info(index)
        images = [session.frame(c, info['cameras'][c]['frame_index']) for c in ('cam0', 'cam1')]
        return response(suggest_document(images, document, session.cal, data.get('band_px', 12)))

    return app
