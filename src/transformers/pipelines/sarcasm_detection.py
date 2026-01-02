import numpy as np 
from .base import Pipeline, build_pipeline_init_args
from ..utils import add_end_docstrings, build_pipeline_init_args

if is_torch_available(): 
    from ..models.auto.modeling_auto import MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES

# softmax helper function
def softmax(_outputs):
    maxes = np.max(_outputs, axis=-1, keepdims=True)
    shifted_exp = np.exp(_outputs - maxes)
    return shifted_exp / shifted_exp.sum(axis=-1, keepdims=True)

@add_end_docstrings(build_pipeline_init_args(has_tokenizer=True), r"""
    This pieline is implented by Sandy Thomas.
    This pipeline will be used to detect sarcasm in text.
    will continue to add more features/explaination to the pipeline in the future.
    """)

class SarcasmDectectionPipeline(Pipeline):
    # class attributes
    _load_processor = False
    _load_image_processor = False
    _load_feature_extractor = False
    _load_tokenizer = True

    #methods
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.check_model_type(MODEL_FOR_SEQUENCE_CLASSIFICATION_MAPPING_NAMES)

    def _sanitize_parameters(self, **kwargs):
        preprocess_kwargs = {}
        forward_kwargs = {}
        postprocess_kwargs = {}

        #logic to sort parameters(coming soon)

        return preprocess_kwargs, forward_kwargs, postprocess_kwargs

    def preprocess(self, inputs, **preprocess_kwargs):
        #tokenizer to process inputs

        return self.tokenizer (
            inputs,
            return_tensors="pt",
            **kwargs
        )