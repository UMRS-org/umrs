import spacy
import torch


class EmbeddingModel:
    def __init__(
        self,
        model_name: str,
        type: str,
        return_type: str,
        embedding_vector_size: int,
        max_tokens: int | None,
        model,
        input_type: str,
        compute_embeddings,
        modality,
        spacy_model,
        tokenizer,
    ):
        self.model_name = model_name
        self.type = type
        self.return_type = return_type
        self.embedding_vector_size = int(embedding_vector_size)
        self.max_tokens = int(max_tokens) if max_tokens is not None else None
        self.input_type = input_type
        self.model = model
        self.modality = modality
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = tokenizer
        if self.model and hasattr(self.model, "to"):
            self.model.to(self.device)
        if compute_embeddings:
            self.compute_embeddings = compute_embeddings.__get__(
                self
            )  # Bind the method to the instance
        else:
            self.compute_embeddings = None
        if spacy_model:
            self.nlp = spacy.load(spacy_model, disable=["ner", "tagger", "parser"])
            self.nlp.add_pipe("sentencizer")  # simple sentence seperator
        else:
            self.nlp = None

_MODEL_CACHE = {}

################################ Models loading  ###########################
#: Bucket-model schemes that import a workflow's step modules and run their
#: ``setup()`` inside this server process.
_SERVER_SIDE_WORKFLOW_SCHEMES = ("user_script://", "user_workflow://")


def _check_server_side_workflow(model_type):
    """ADR-074 D-2: uploaded step code never runs in the UMRS server. These
    schemes load only on a site that chose the recorded legacy transition
    (``step_executor.uploaded_code: legacy_in_process``)."""
    if not str(model_type).startswith(_SERVER_SIDE_WORKFLOW_SCHEMES):
        return
    from umrs.shared.uploaded_code import LEGACY_IN_PROCESS, uploaded_code_policy

    if uploaded_code_policy() == LEGACY_IN_PROCESS:
        return
    scheme = model_type.split("://", 1)[0]
    raise ValueError(
        f"model_type {scheme}:// imports uploaded workflow code into the UMRS "
        "server and is refused on this site (ADR-074 D-2); run the workflow "
        "through the workflow runner instead"
    )


#  Load the Model Dynamically Based on Type
def load_model(model_cfg, modality, task=None):
    model_name = model_cfg["model_name"]
    vector_size = model_cfg["vector_size"]
    model_type = model_cfg["model_type"]
    return_type = model_cfg["return_type"]

    _check_server_side_workflow(model_type)

    spacy_model = model_cfg.get("spacy_model", None)
    cache_key = (
            model_type,
            model_name,
            spacy_model,
            modality,
            task,
        )
    
    if cache_key in _MODEL_CACHE:
        print(f"Model '{model_name}' already loaded from cache")
        return _MODEL_CACHE[cache_key]

    spec = _load_family_spec(model_type, model_cfg, modality, task, vector_size, return_type)

    # Create and return the EmbeddingModel object
    em = EmbeddingModel(
        model_name,
        spec["type"],
        spec["return_type"],
        spec["vector_size"],
        spec["max_tokens"],
        spec["model"],
        spec["input_type"],
        spec["compute_embeddings_func"],
        modality,
        spacy_model,
        spec["tokenizer"],
    )

    # Attach extra attributes for vision models
    if model_type == "HMAE":
        em._hmae_config = spec["extras"]["hmae_config"]
        em.device = spec["extras"]["device"]
        em.model.to(em.device)  # EmbeddingModel.__init__ moved it to cuda/cpu, not mps
    elif model_type == "SAM3":
        em._sam3_processor = spec["extras"]["sam3_processor"]

    _MODEL_CACHE[cache_key] = em
    return em


def _load_family_spec(model_type, model_cfg, modality, task, vector_size, return_type):
    """Dispatch to a per-family loader; raises on unsupported types."""
    if model_type in ("SentenceTransformer", "Resnet-50", "TransformerEncoder",
                      "MAE", "HMAE", "SAM3"):
        return _load_local_model_spec(model_type, model_cfg, modality, task,
                                      vector_size, return_type)
    if model_type.startswith("openai://"):
        return _load_openai_spec(model_type, model_cfg, vector_size, return_type)
    if model_type.startswith(("user_script://", "user_workflow://",
                              "pipeline://", "rivault://")):
        return _load_pipeline_spec(model_type, model_cfg, modality, task,
                                   vector_size, return_type)
    raise ValueError(f"Unsupported model type: {model_type}")


def _load_local_model_spec(model_type, model_cfg, modality, task,
                           vector_size, return_type):
    """SentenceTransformer/Resnet/TransformerEncoder/MAE/HMAE/SAM3 families."""
    cfg_file = model_cfg.get("model_cfg_file", None)
    checkpoint_path = model_cfg.get("checkpoint_path", None)
    spec = _base_spec(vector_size, return_type)
    if model_type == "SentenceTransformer":
        from .sentence_transformers import (
            load_sentence_transformers_model,
            sentence_transformers,
        )
        spec["model"] = load_sentence_transformers_model(model_cfg["model_name"])
        spec["tokenizer"] = spec["model"]._first_module().tokenizer
        spec["max_tokens"] = getattr(spec["tokenizer"], "model_max_length", None)
        spec["compute_embeddings_func"], spec["input_type"] = sentence_transformers(modality)
    elif model_type == "Resnet-50":
        from .resnet_50 import compute_embeddings_resnet_50, load_resnet50
        spec["model"] = load_resnet50(checkpoint_path)
        spec["compute_embeddings_func"] = compute_embeddings_resnet_50
        spec["input_type"] = "image"
    elif model_type == "TransformerEncoder":
        from .transformer_encoder import (
            compute_embeddings_transformer_encoder,
            load_transformer_encoder,
        )
        spec["model"], spec["tokenizer"] = load_transformer_encoder(model_cfg["model_name"])
        spec["max_tokens"] = spec["tokenizer"].model_max_length
        spec["compute_embeddings_func"] = compute_embeddings_transformer_encoder
        spec["input_type"] = "text"
    elif model_type == "MAE":
        from .masked_autoencoder import (
            compute_embeddings_masked_autoencoder,
            load_masked_autoencoder,
        )
        spec["model"] = load_masked_autoencoder(cfg_file, checkpoint_path)
        spec["compute_embeddings_func"] = compute_embeddings_masked_autoencoder
        spec["input_type"] = "raw_image"
    elif model_type == "HMAE":
        spec.update(_load_hmae_spec(model_cfg, modality, task, cfg_file, checkpoint_path))
    elif model_type == "SAM3":
        spec.update(_load_sam3_spec(model_cfg))
    return spec


def _base_spec(vector_size, return_type):
    """Common spec skeleton (loaded type, no extras)."""
    return {
        "model": None,
        "type": "loaded",
        "compute_embeddings_func": None,
        "input_type": None,
        "tokenizer": None,
        "max_tokens": None,
        "return_type": return_type,
        "vector_size": vector_size,
        "extras": {},
    }


def _load_hmae_spec(model_cfg, modality, task, cfg_file, checkpoint_path):
    from .hmae_inference import load_hmae_model, make_hmae_compute_func
    model, device, hmae_config = load_hmae_model(cfg_file, checkpoint_path)
    return {
        "model": model,
        "compute_embeddings_func": make_hmae_compute_func(modality, cfg_file, task=task),
        "input_type": "raw_image",
        "extras": {"hmae_config": hmae_config, "device": device},
    }


def _load_sam3_spec(model_cfg):
    from .sam3_segmentation import compute_sam3_segmentation, load_sam3_model
    sam3_model, sam3_processor, _sam3_device = load_sam3_model(model_cfg["model_name"])
    return {
        "model": sam3_model,
        "compute_embeddings_func": compute_sam3_segmentation,
        "input_type": "image",
        "extras": {"sam3_processor": sam3_processor},
    }


def _load_hub_tokenizer(model_name):
    """The openai:// spec's tokenizer, bounded like the local families (issue #635)."""
    from transformers import AutoTokenizer

    from umrs.shared.bounded_load import load_bounded

    return load_bounded(
        f"tokenizer:{model_name}", lambda: AutoTokenizer.from_pretrained(model_name)
    )


def _load_openai_spec(model_type, model_cfg, vector_size, return_type):
    """openai:// pseudo-scheme → remote (vLLM/OpenAI-compatible) compute closure."""
    from .openai_api import (
        get_max_tokens_from_vllm,
        is_server_alive,
        make_openai_compute_embeddings,
    )
    model_url = model_type[len("openai://") :]
    api_key = model_cfg.get("api_key")
    model_name = model_cfg["model_name"]

    tokenizer = _load_hub_tokenizer(model_name)
    max_tokens = get_max_tokens_from_vllm(model_url, model_name, api_key=api_key)
    if max_tokens is None:
        max_tokens = getattr(tokenizer, "model_max_length", 512)
        print(
            f"[INFO] vLLM max_token field not exposed (LiteLLM proxy?); using tokenizer max_length={max_tokens}"
        )
    if not is_server_alive(model_url, api_key=api_key):
        raise RuntimeError(
            f"Cannot reach OpenAI-compatible server at {model_url}.\n"
            "Check that it is running and reachable from UMRS server."
        )
    spec = _base_spec(vector_size, return_type)
    spec.update(
        type="openai",
        tokenizer=tokenizer,
        max_tokens=max_tokens,
        compute_embeddings_func=make_openai_compute_embeddings(
            model_url, model_name, api_key=api_key
        ),
        input_type="text",
    )
    return spec


def _load_pipeline_spec(model_type, model_cfg, modality, task, vector_size, return_type):
    """user_script://, user_workflow://, pipeline://, rivault:// families."""
    if model_type.startswith("user_script://"):
        return _user_script_spec(model_type, vector_size, return_type)
    if model_type.startswith("user_workflow://"):
        return _user_workflow_spec(model_type, vector_size, return_type)

    spec = _base_spec(vector_size, return_type)
    model = model_cfg
    kind = "pipeline" if model_type.startswith("pipeline://") else "rivault"
    if kind == "rivault":
        model["model_type"] = model_type[len("rivault://") :]
    else:
        model["model_type"] = model_type
    model["_modality"] = modality
    model["_task"] = task
    spec.update(model=model, type=kind)
    return spec


def _user_script_spec(model_type, vector_size, return_type):
    from umrs.pipeline_sdk.adapter import EmbeddingAdapter
    from umrs.pipeline_sdk.workflow import WorkflowPipeline

    source_uri = model_type[len("user_script://") :]
    pipeline = WorkflowPipeline(source_uri)
    adapter = EmbeddingAdapter(pipeline)

    # Wrap adapter call so EmbeddingModel.__get__ rebinding does not
    # replace the adapter's ``self`` with the EmbeddingModel instance.
    def _user_script_compute(_self, s3, s3_keys, path_to_bucket, output_bucket, **kwargs):
        return adapter.compute_embeddings(
            s3, s3_keys, path_to_bucket, output_bucket, **kwargs
        )

    spec = _base_spec(vector_size, return_type)
    spec.update(
        type="user_script",
        compute_embeddings_func=_user_script_compute,
        input_type="raw_image",  # steps handle their own I/O from S3
        return_type=pipeline.workflow.output.return_type,
        vector_size=pipeline.workflow.output.embedding_vector_size or vector_size,
    )
    return spec


def _user_workflow_spec(model_type, vector_size, return_type):
    from umrs.inference.plugins.user_workflow import (
        UserWorkflow,
        UserWorkflowRunner,
    )
    from umrs.pipeline_sdk.workflow import WorkflowPipeline

    source_uri = model_type[len("user_workflow://") :]
    pipeline = WorkflowPipeline(source_uri)
    uw = UserWorkflow.from_workflow_definition(pipeline.workflow)
    runner = UserWorkflowRunner(uw)

    # Same __get__ rebinding guard as user_script://
    def _user_workflow_compute(_self, *args, **kwargs):
        return runner.run(*args, **kwargs)

    spec = _base_spec(vector_size, return_type)
    spec.update(
        type="user_workflow",
        compute_embeddings_func=_user_workflow_compute,
        input_type="raw_image",
        return_type=pipeline.workflow.output.return_type,
        vector_size=pipeline.workflow.output.embedding_vector_size or vector_size,
    )
    return spec
