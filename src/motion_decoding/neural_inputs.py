"""Optional CNN-LSTM signal and common-window policies; defaults remain unchanged."""
from src.motion_reconstruction.tum_native.schema import Q_NAMES


def validate_input_options(config):
    fields={'emg_signal','waveform_input_standardization','window_validity_targets'}
    if fields.intersection(config) and config.get('model')!='cnn_lstm':
        raise ValueError('Optional neural input policies require CNN-LSTM')
    signal=config.get('emg_signal','emg_bandpass')
    standardization=config.get('waveform_input_standardization','training_zscore')
    if (signal,standardization) not in {('emg_bandpass','training_zscore'),('emg_normalized','identity')}:
        raise ValueError('Use bandpass + training_zscore or preprocessed normalized envelope + identity')
    if signal!='emg_bandpass' and config.get('input_representation','waveform')!='waveform':
        raise ValueError('Normalized-envelope input currently requires waveform representation')
    validity=config.get('window_validity_targets')
    if validity is not None:
        predicted=config.get('targets')
        if (config.get('target')!='angle' or config.get('input_representation','waveform')!='waveform'
                or not isinstance(validity,list) or not validity
                or any(not isinstance(v,str) or v not in Q_NAMES[3:] for v in validity)
                or len(set(validity))!=len(validity) or not isinstance(predicted,list)
                or any(not isinstance(v,str) for v in predicted) or not set(predicted).issubset(validity)):
            raise ValueError('window_validity_targets must contain all predicted angles and use valid unique angle names')
    return signal,standardization,validity
