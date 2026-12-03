#!/usr/bin/env python3
"""Run the recorded-wave analysis demonstration with synthetic data."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from camera.wave_analysis.config import template, validate_config
from camera.wave_analysis.dataset import build_dataset
from camera.wave_analysis.wave_features import measure_profiles
from camera.wave_analysis.auto_tracking import propose_tracks
from camera.wave_analysis.suggestions import suggest_trace, evaluate_traces
from camera.wave_analysis.prediction import train_prediction
from camera.wave_analysis.pipeline import digest, export_profiles, measure_analysis, table
from camera.wave_analysis.reports import json_text, output_path, write_csv


def build_synthetic_profiles(output_dir):
    """Create a new synthetic trial, profiles, reviewed truth links and dataset."""
    output=output_path('/synthetic_source_not_an_experiment',output_dir)
    output.mkdir(parents=True,exist_ok=False)
    config=template()
    config.update(trial_id='SYNTHETIC_DEMO',calibration_hashes={'synthetic':'not-a-calibration'},
        frame_verified=True,frame_evidence='Synthetic coordinate definition only',
        board_to_tank_mm=np.eye(4).tolist(),still_water_z_mm=0,still_water_sigma_mm=0,
        slice_x_mm=0,slice_halfwidth_mm=1,y_range_mm=[0,2000],max_gap_mm=10,
        max_host_gap_ms=10,propagation_direction=1,min_wave_height_mm=5,
        min_samples_per_wave=9,max_track_gap_s=.3,still_water_depth_mm=150,
        notes='Synthetic software demonstration. No experimental validation.')
    config=validate_config(config)
    documents=[]
    times=[0,.11,.23,.37,.52]
    for index,time in enumerate(times):
        y=np.linspace(0,2,1001)
        eta=.01*np.cos(2*np.pi*(y-.12*time)/.4)
        pair=dict(pair_index=index,frame_indices=[index,index],host_gap_ms=0,
            representative_elapsed_seconds=time,cameras={c:dict(elapsed_ns=round(time*1e9)) for c in ('cam0','cam1')})
        points=[dict(id=f'p{i}',status='verified',mask_ids=[],cam0=None,cam1=None,
            geometry=dict(valid=True,X_board_mm=[0,float(yy*1000),float(zz*1000)])) for i,(yy,zz) in enumerate(zip(y,eta))]
        documents.append(dict(annotations=dict(pair=pair,revision=1),reconstructed=points))
    summary=export_profiles(output,documents,config,None)
    (output/'reconstruction.json').write_text(json_text(documents))
    write_csv(output/'breaking_events.csv',[],['wave_id','observed','observation_complete','elapsed_ns'])
    manifest=dict(source_session='/synthetic_source_not_an_experiment',calibration_hashes=config['calibration_hashes'],
        status='SYNTHETIC SOFTWARE DEMO',profile_inputs_sha256={name:digest(output/name) for name in
        ('profiles.json','physical_config.json','reconstruction.json','breaking_events.csv')})
    (output/'analysis_manifest.json').write_text(json_text(manifest))
    profiles=json.loads((output/'profiles.json').read_text())
    features,_,_=measure_profiles(profiles,config)
    observations=[]
    for index,time in enumerate(times):
        # Ground truth is available in this demonstration only.
        crest=min((w for w in features if w['pair_index']==index),key=lambda w:abs(w['crest_y_m']-(.8+.12*time)))
        observations.append(dict(pair_index=index,feature_id=crest['feature_id']))
    links=output/'synthetic_truth_tracks.json'
    links.write_text(json_text([dict(track_id='synthetic_crest',kind='crest',reviewed=True,
        evidence='Known synthetic traveling-wave identity, not an image tracking algorithm',observations=observations)]))
    measurements=measure_analysis(output,tracks_path=links)
    dataset=build_dataset([output/'measurements'],output.parent/(output.name+'_dataset'))
    return dict(profiles=summary,measurements=measurements,dataset=dataset)


def run(output_dir):
    """Write synthetic profiles, tracks, image proposals and predictive artifacts."""
    output = output_path('/synthetic_demo_source', output_dir)
    output.mkdir(parents=True, exist_ok=False)
    build_synthetic_profiles(output/'profiles')
    data = json.loads((output/'profiles/measurements/measurements.json').read_text())
    result = propose_tracks(data['profiles'], data['features'], data['config'], max_speed_m_s=.3)
    (output/'automatic_tracks.json').write_text(json_text(result))
    image = np.zeros((120, 320, 3), np.uint8)
    truth = []
    for x in range(320):
        y = round(60+8*np.sin(x/30)); image[y:, x] = 200; truth.append([x, y])
    suggestion = suggest_trace(image, [[0,60], [319,60]], band_px=15)
    for line in suggestion['segments']:
        cv2.polylines(image, [np.asarray(line, np.int32)], False, (0,0,255), 1)
    cv2.imwrite(str(output/'synthetic_edge_proposals.png'), image)
    (output/'synthetic_detection.json').write_text(json_text(dict(suggestion=suggestion,
        evaluation=evaluate_traces([truth], suggestion['segments']))))
    rows, locations = [], []
    rng = np.random.default_rng(1729)
    for split in ('train', 'validation', 'test'):
        for i in range(12):
            label = i%2; trial = f'SYNTHETIC_{split}_{i}'
            rows.append(dict(trial_id=trial, wave_id='w', split=split, experimentally_validated=False,
                breaking_observed='yes' if label else 'no', onset_time_s=2 if label else None,
                prebreaking_by_recorded_times=True, latest_frame_time_s=.5, exposure_time_sigma_s=.002,
                steepness=.12+.18*label+rng.normal(0,.03), kh=1+i*.1, H_over_h=.1+.03*label,
                skewness=.1*label, asymmetry=-.1*label, causal_phase_speed_m_s=.15,
                paddle_sweep_angle_deg=15+10*label, driving_frequency_hz=1, still_water_depth_mm=150))
            if label: locations.append(dict(trial_id=trial, wave_id='w', y_m=.8+.01*i,
                verified=True, evidence='Artificial label, not a measured onset'))
    source=output/'toy_dataset'; source.mkdir()
    table(source/'research_dataset.csv', rows, [])
    (source/'analysis_manifest.json').write_text(json_text(dict(data_kind='synthetic',
        dataset_sha256=digest(source/'research_dataset.csv'),
        note='Artificial class-dependent feature distributions; no hydrodynamic breaking model')))
    locations_path=output/'toy_locations.json'; locations_path.write_text(json_text(locations))
    # Model outputs must be separate from the input dataset.
    prediction=train_prediction(source, output/'toy_models', observation_time_s=1,
                                locations_path=locations_path, synthetic=True)
    return dict(output_dir=str(output), automatic_tracks=len(result['tracks']),
                prediction=prediction, status='Synthetic software exercise only')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    print(run(parser.parse_args(argv).output_dir))


if __name__ == '__main__':
    main()
