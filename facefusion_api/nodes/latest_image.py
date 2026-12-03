"""ComfyUI adapter using the same in-process lifecycle as the legacy nodes."""
import json
from pathlib import Path

import torch

from ..utils import tensor_to_cv2, cv2_result_to_tensor
from ..memory import reserve_latest_memory
from ... import facefusion_engine


DEFAULT_OPTIONS = {
    'face_swapper_model': 'hyperswap_1c_256', 'pixel_boost': '1024x1024',
    'face_landmarker_model': '2dfan4', 'mask_preset': 'occlusion', 'face_occluder_model': 'xseg_3',
    'face_selector_mode': 'many', 'face_swapper_weight': 0.5, 'face_mask_blur': 0.3,
    'face_enhancer': 'none', 'face_enhancer_blend': 80, 'expression_restorer_factor': 0,
}


def encode_settings(options):
    values = DEFAULT_OPTIONS | options
    masks = {
        'box': ['box'], 'occlusion': ['box', 'occlusion'],
        'region': ['box', 'region'], 'preserve-mouth': ['box', 'region'],
        'full': ['box', 'occlusion', 'region'],
        'full-preserve-mouth': ['box', 'occlusion', 'region'],
    }
    settings = {
        'face_swapper_model': values['face_swapper_model'], 'face_swapper_pixel_boost': values['pixel_boost'],
        'face_landmarker_model': values['face_landmarker_model'], 'face_mask_types': masks[values['mask_preset']],
        'face_occluder_model': values['face_occluder_model'], 'face_selector_mode': values['face_selector_mode'],
        'face_swapper_weight': values['face_swapper_weight'], 'face_mask_blur': values['face_mask_blur'],
        'face_enhancer_model': values['face_enhancer'] if values['face_enhancer'] != 'none' else 'gfpgan_1.4',
        'face_enhancer_blend': values['face_enhancer_blend'],
        'expression_restorer_factor': values['expression_restorer_factor'],
        'face_mask_regions': ['skin', 'nose'] if 'preserve-mouth' in values['mask_preset'] else
                             ['skin', 'nose', 'mouth', 'upper-lip', 'lower-lip'],
    }
    return settings


class FaceFusionLatestImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'source_images': ('IMAGE',), 'target_image': ('IMAGE',),
            'face_swapper_model': (['hyperswap_1c_256', 'hyperswap_1a_256', 'hyperswap_1b_256', 'alphaface_256', 'inswapper_128'],),
            'pixel_boost': (['256x256', '512x512', '768x768', '1024x1024'], {'default': '1024x1024'}),
            'face_landmarker_model': (['2dfan4', 'hrffa', 'peppa_wutz', 'many'],),
            'mask_preset': (['box', 'occlusion', 'region', 'preserve-mouth', 'full', 'full-preserve-mouth'], {'default': 'occlusion'}),
            'face_occluder_model': (['xseg_1', 'xseg_2', 'xseg_3', 'many'], {'default': 'xseg_3'}),
            'face_selector_mode': (['many', 'one'],),
            'execution_provider': (['auto', 'cpu', 'rocm', 'migraphx', 'cuda', 'coreml', 'directml'],),
            'face_swapper_weight': ('FLOAT', {'default': 0.5, 'min': 0., 'max': 1., 'step': 0.05}),
            'face_mask_blur': ('FLOAT', {'default': 0.3, 'min': 0., 'max': 1., 'step': 0.05}),
            'face_enhancer': (['none', 'gfpgan_1.4', 'codeformer', 'gpen_bfr_512', 'gpen_bfr_1024'],),
            'face_enhancer_blend': ('INT', {'default': 80, 'min': 0, 'max': 100}),
            'expression_restorer_factor': ('INT', {'default': 0, 'min': 0, 'max': 100}),
        }}

    RETURN_TYPES = ('IMAGE',)
    FUNCTION = 'process'
    CATEGORY = 'FaceFusion/3.9.2'
    DESCRIPTION = ('Pinned official FaceFusion 3.9.2 image engine. '
                   'Downloads and verifies selected model assets; preserves installed ONNX Runtime. '
                   'Missing-source/inference errors are explicit; zero target faces pass through unchanged.')

    @staticmethod
    def process(source_images, target_image, face_swapper_model='hyperswap_1c_256',
                pixel_boost='1024x1024', face_landmarker_model='2dfan4', mask_preset='occlusion',
                face_occluder_model='xseg_3', face_selector_mode='many', execution_provider='auto',
                face_swapper_weight=0.5, face_mask_blur=0.3, face_enhancer='none',
                face_enhancer_blend=80, expression_restorer_factor=0,
                _variants=None, _continue_on_error=False, _return_metadata=False):
        import folder_paths
        import onnxruntime
        providers = onnxruntime.get_available_providers()
        if execution_provider == 'auto':
            execution_provider = next((name for name, value in [
                ('rocm', 'ROCMExecutionProvider'), ('cuda', 'CUDAExecutionProvider'),
                ('coreml', 'CoreMLExecutionProvider'), ('directml', 'DmlExecutionProvider'),
            ] if value in providers), 'cpu')
        arguments = locals()
        base_options = {key: arguments[key] for key in DEFAULT_OPTIONS}
        if source_images.ndim == 3: source_images = source_images.unsqueeze(0)
        if target_image.ndim == 3: target_image = target_image.unsqueeze(0)
        source = tensor_to_cv2(source_images[:1])
        tasks = []
        for index in range(len(target_image)):
            target = tensor_to_cv2(target_image[index:index+1])
            for variant_index, overrides in enumerate(_variants or [{}]):
                options = base_options | overrides
                tasks.append({'id': f'{index}:{variant_index}', 'source': source, 'target': target,
                              'target_index': index, 'settings': encode_settings(options),
                              'enhance': options['face_enhancer'] != 'none',
                              'restore_expression': options['expression_restorer_factor'] > 0})
        records = facefusion_engine.run({'model_directory': str(Path(folder_paths.models_dir) / 'facefusion-3.9.2'),
                                         'provider': execution_provider, 'tasks': tasks,
                                         'continue_on_error': _continue_on_error}, reserve_memory=reserve_latest_memory)
        active = sorted({p for r in records for session in r.get('sessions', []) for p in session['providers']})
        faces = sum(r.get('faces', 0) for r in records)
        print(f'[FaceFusion 3.9.2] processed {len(tasks)} image(s), swapped {faces} face(s), session providers: {active}')
        outputs = []
        for task, record in zip(tasks, records):
            if 'frame' not in record:
                if _continue_on_error:
                    continue
                raise RuntimeError('FaceFusion did not produce an image')
            index = task['target_index']
            outputs.append(cv2_result_to_tensor(record['frame'], target_image[index:index+1]))
        metadata = [{k:v for k,v in r.items() if k != 'frame'} for r in records]
        if not outputs:
            raise RuntimeError('No FaceFusion variant succeeded: '+json.dumps(metadata))
        images = torch.cat(outputs, dim=0)
        return (images, json.dumps(metadata)) if _return_metadata else (images,)


class FaceFusionCompareImage:
    """Evaluate presets on identical targets while sharing engine/model setup."""
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'source_images': ('IMAGE',), 'target_image': ('IMAGE',),
            'variants_json': ('STRING', {'multiline': True, 'default': '[{"mask_preset":"box"},{"mask_preset":"occlusion"},{"mask_preset":"full"},{"mask_preset":"full-preserve-mouth"}]'}),
            'execution_provider': FaceFusionLatestImage.INPUT_TYPES()['required']['execution_provider'],
        }}
    RETURN_TYPES = ('IMAGE', 'STRING')
    RETURN_NAMES = ('images', 'measurements_json')
    FUNCTION = 'process'
    CATEGORY = 'FaceFusion/3.9.2'
    DESCRIPTION = 'Same engine as the image node. Target-major, preset-minor output order. Failed variants are reported in measurements_json; successful outputs retain that order.'

    @staticmethod
    def process(source_images, target_image, variants_json, execution_provider='auto'):
        variants = json.loads(variants_json)
        if not isinstance(variants, list) or not 1 <= len(variants) <= 64:
            raise ValueError('Provide a list of 1–64 preset objects')
        schema = FaceFusionLatestImage.INPUT_TYPES()['required']
        options = []
        for variant in variants:
            if not isinstance(variant, dict): raise ValueError('Each preset must be an object')
            values = dict(variant)
            provider = values.pop('execution_provider', execution_provider)
            if provider not in [execution_provider, 'auto']:
                raise ValueError('All presets must use the same execution provider')
            for key, value in values.items():
                if key not in DEFAULT_OPTIONS: raise ValueError(f'Unknown preset option: {key}')
                spec = schema[key]
                if isinstance(spec[0], list) and value not in spec[0]:
                    raise ValueError(f'Invalid {key}: {value}')
                if spec[0] in ['INT', 'FLOAT']:
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError(f'{key} must be numeric')
                    if not spec[1]['min'] <= value <= spec[1]['max']:
                        raise ValueError(f'{key} outside allowed range')
            options.append(values)
        images, measurements = FaceFusionLatestImage.process(source_images, target_image, execution_provider=execution_provider,
                                                             _variants=options, _continue_on_error=True, _return_metadata=True)
        return {'ui': {'text': [measurements]}, 'result': (images, measurements)}
