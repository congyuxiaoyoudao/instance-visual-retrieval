"""Local Gradio UI, also launchable inside the assignment notebook."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from PIL import ImageOps
from .data import DATASETS, RevisitedDataset
from .deep import DeepExtractor
from .experiments import CONFIGS
from .evaluation import protocol_ground_truth
from .search import cosine_search
from . import efficiency

RETRIEVAL_MODES = {"exact_cosine": "Exact cosine", "sign_hash": "Binary sign hash"}

class RetrievalDemo:
    def __init__(self, root, dataset="roxford5k", method="dino_s14_518_cls", device=None):
        self.root = Path(root)
        self.method = method
        self._datasets = {}
        self._query_indices = {}
        self._binary_databases = {}
        self.dataset, self.record, self.database = self._dataset_data(dataset)
        self.extractor = DeepExtractor(CONFIGS[method], device=device)

    def _dataset_data(self, name):
        """Reuse features for each dataset without changing another session's selection."""
        if name not in DATASETS:
            raise ValueError(f"Unknown dataset: {name}")
        if name not in self._datasets:
            dataset = RevisitedDataset(self.root / "data", name)
            record = json.loads((self.root / "results" / "coursework" / f"{name}__{self.method}.json").read_text())
            with np.load(self.root / record["feature_path"]) as z:
                database = z["database"]
            self._datasets[name] = dataset, record, database
        return self._datasets[name]

    @staticmethod
    def _image_key(image):
        image = image.convert("RGB")
        return image.size, hashlib.sha256(image.tobytes()).digest()

    def _query_index(self, image, dataset):
        """Match exact official crops; edited or unknown uploads have no ground truth."""
        if dataset.name not in self._query_indices:
            indices = {}
            for index in range(len(dataset.qimlist)):
                key = self._image_key(dataset.image(index, query=True))
                # Identical crops with multiple query identities are ambiguous.
                indices[key] = None if key in indices else index
            self._query_indices[dataset.name] = indices
        return self._query_indices[dataset.name].get(self._image_key(image))

    def _binary_database(self, name, record, database):
        config = record["config"]
        if config.get("family") != "dinov2" or config.get("pooling") != "cls":
            raise ValueError("Binary sign hashing requires DINO CLS features.")
        version = efficiency._sha256(efficiency.__file__)
        cached = self._binary_databases.get(name)
        if cached is not None and cached[0] == version:
            return cached[1], 0.0
        start = time.perf_counter()
        codes = efficiency.sign_hash(database)
        if database.shape[1] % 8 or codes.dtype != np.uint8 or codes.shape != (len(database), database.shape[1] // 8):
            raise ValueError("sign_hash must return packed uint8 [N, D // 8] codes.")
        # Do not cache an index until both coursework functions are available.
        efficiency.hamming_search(codes[:2], codes[:1])
        self._binary_databases[name] = version, codes
        return codes, (time.perf_counter() - start) * 1000

    def _benchmark_metrics(self, name, record, retrieval):
        if retrieval == "exact_cosine":
            return record["metrics"]
        path = self.root / "results" / "efficiency" / self.method / name / "results.json"
        if not path.exists():
            return None
        result = json.loads(path.read_text())
        manifest = self.root / "results" / "coursework" / f"{name}__{self.method}.json"
        if (result.get("dataset") != name or result.get("method") != self.method
                or result.get("annotation_sha256") != record["annotation_sha256"]
                or result.get("manifest_sha256") != efficiency._sha256(manifest)
                or result.get("feature_sha256") != efficiency._sha256(self.root / record["feature_path"])
                or result.get("implementation_sha256") != efficiency._sha256(efficiency.__file__)):
            return None
        return next((r["metrics"] for r in result["records"] if r["variant"] == "sign_hash"), None)

    def search(self, image, dataset=None, protocol="hard", retrieval="exact_cosine"):
        if image is None:
            raise ValueError("Please upload a query image.")
        if protocol not in ("medium", "hard"):
            raise ValueError(f"Unsupported protocol: {protocol}")
        if retrieval not in RETRIEVAL_MODES:
            raise ValueError(f"Unsupported retrieval mode: {retrieval}")
        dataset, record, database = self._dataset_data(dataset or self.dataset.name)
        start = time.perf_counter()
        index_build_ms = 0.0
        if retrieval == "sign_hash":
            codes, index_build_ms = self._binary_database(dataset.name, record, database)
        query_index = self._query_index(image, dataset)
        positive, ignored = set(), set()
        if query_index is not None:
            truth = protocol_ground_truth(dataset.gnd, protocol)[query_index]
            positive, ignored = set(truth["ok"]), set(truth["junk"])
        feature = self.extractor.encode(image.convert("RGB"))
        search_start = time.perf_counter()
        if retrieval == "sign_hash":
            ranks, scores = efficiency.hamming_search(codes, efficiency.sign_hash(feature[None]))
        else:
            ranks, scores = cosine_search(database, feature[None])
        search_ms = (time.perf_counter() - search_start) * 1000
        gallery = []
        for j, i in enumerate(ranks[:10, 0]):
            result = dataset.image(int(i))
            label = "Unlabeled"
            if query_index is not None:
                if i in positive:
                    label, color = "Positive", "#1a9850"
                elif i in ignored:
                    label, color = "Ignored", "#888888"
                else:
                    label, color = "Negative", "#d73027"
                border = max(4, round(min(result.size) * 0.025))
                result = ImageOps.expand(result, border=border, fill=color)
            score = f"Hamming={int(scores[i, 0])}" if retrieval == "sign_hash" else f"cosine={scores[i, 0]:.4f}"
            gallery.append((result, f"#{j + 1}  {label}  {score}"))
        elapsed = (time.perf_counter() - start) * 1000
        metrics = self._benchmark_metrics(dataset.name, record, retrieval)
        return gallery, {"method": self.method, "dataset": dataset.name,
                         "query_index": query_index, "protocol": protocol,
                         "retrieval": retrieval, "search_ms": round(search_ms, 3),
                         "index_build_ms": round(index_build_ms, 3),
                         "bytes_per_image": int(codes.shape[1] if retrieval == "sign_hash" else database.shape[1] * 4),
                         "response_ms_including_encoding_and_image_loading": round(elapsed, 1),
                         "benchmark_M_mAP": round(metrics["medium"]["mAP"], 1) if metrics else None,
                         "benchmark_H_mAP": round(metrics["hard"]["mAP"], 1) if metrics else None,
                         "note": "mAP is benchmark-wide, not a score for the uploaded query."}

    def build(self):
        import gradio as gr

        # Gradio 5 chooses built-in upload text from the browser locale.
        # Use its own locale setter; discover the bundled module so asset hashes
        # are not hard-coded and no browser preferences are changed.
        assets = Path(gr.__file__).parent / "templates" / "frontend" / "assets"
        locale_module = next(path.name for path in assets.glob("index-*.js")
                             if "as changeLocale" in path.read_text(encoding="utf-8"))
        english_ui = f"""async () => {{
            const {{ changeLocale }} = await import(new URL(
                './assets/{locale_module}', window.location.href).href);
            changeLocale('en');
        }}"""

        def summary(name, retrieval="exact_cosine", info=None, message=None):
            _, record, database = self._dataset_data(name)
            annotation = "Choose an official query below, or upload your own image."
            response, search_time, preparation = "—", "—", "—"
            metrics = self._benchmark_metrics(name, record, retrieval) if info is None else None
            map_m = info["benchmark_M_mAP"] if info else (metrics["medium"]["mAP"] if metrics else None)
            map_h = info["benchmark_H_mAP"] if info else (metrics["hard"]["mAP"] if metrics else None)
            payload = database.shape[1] // 8 if retrieval == "sign_hash" else database.shape[1] * 4
            if info is not None:
                annotation = (f"Query {info['query_index']} · {info['protocol'].capitalize()} protocol"
                              if info["query_index"] is not None else "Uploaded query · no official relevance labels")
                response = f"{info['response_ms_including_encoding_and_image_loading']:.1f} ms"
                search_time = f"{info['search_ms']:.3f} ms"
                preparation = f"{info['index_build_ms']:.3f} ms" if info["index_build_ms"] else "Cached"
            if message:
                annotation = message
            m_text = f"{map_m:.1f}%" if map_m is not None else "Not evaluated"
            h_text = f"{map_h:.1f}%" if map_h is not None else "Not evaluated"
            extra = (f"| Hash index preparation | {preparation} |\n" if retrieval == "sign_hash" else "")
            note = (" Binary hashing uses all CLS signs; lower Hamming distance is better. "
                    "Run the notebook efficiency experiment to obtain hash mAP."
                    if retrieval == "sign_hash" and map_m is None else "")
            return (f"### Retrieval summary\n\n**{name}** · `{self.method}`\n\n"
                    f"**{RETRIEVAL_MODES[retrieval]}**\n\n"
                    f"{annotation}\n\n"
                    f"| Metric | Value |\n|---|---:|\n"
                    f"| Descriptor bytes / image | {payload:,} |\n"
                    f"| Search time | {search_time} |\n"
                    f"| Response time | {response} |\n"
                    f"{extra}"
                    f"| Medium mAP | {m_text} |\n"
                    f"| Hard mAP | {h_text} |\n\n"
                    "Search time excludes image encoding and index preparation. "
                    "Response time includes encoding, image loading, and first-use index preparation. "
                    "mAP describes the full benchmark, not the selected query."
                    f"{note}")

        def idle_stats(name, retrieval="exact_cosine"):
            return summary(name, retrieval)

        def gallery_label(retrieval):
            return ("Top-10 matches · Hamming distance (lower is better)" if retrieval == "sign_hash"
                    else "Top-10 matches · cosine similarity")

        def on_search(image, name, protocol, retrieval):
            if image is None:
                raise gr.Error("Choose an example or upload a query image first.")
            try:
                gallery, info = self.search(image, name, protocol, retrieval)
            except NotImplementedError:
                if retrieval != "sign_hash":
                    raise
                message = "Binary hashing is not implemented yet. Complete E-HASH1 and E-HASH2 in efficiency.py, then restart the demo."
                gr.Warning(message)
                return gr.update(value=[], label=gallery_label(retrieval)), summary(name, retrieval, message=message)
            return gr.update(value=gallery, label=gallery_label(retrieval)), summary(name, retrieval, info)

        css = """
        #retrieval-summary { background: var(--block-background-fill); padding: 20px;
            border: 1px solid var(--block-border-color); border-radius: var(--block-radius); }
        #retrieval-summary table { width: 100%; }
        #retrieval-summary th, #retrieval-summary td { border-color: var(--border-color-primary); }
        """
        with gr.Blocks(title="Instance Visual Retrieval", theme=gr.themes.Soft(), css=css,
                       js=english_ui) as app:
            gr.Markdown("# Instance visual retrieval\nChoose a query and explore its Top-10 matches. Official queries use the annotated crop.")
            with gr.Group():
                with gr.Row():
                    dataset_selector = gr.Dropdown(list(DATASETS), value=self.dataset.name,
                                                   label="Dataset", interactive=True)
                    config = CONFIGS[self.method]
                    binary_supported = config.family == "dinov2" and config.pooling == "cls"
                    choices = [("Exact cosine", "exact_cosine")]
                    if binary_supported:
                        choices.append((f"Binary hash ({self.database.shape[1]}-bit)", "sign_hash"))
                    retrieval_selector = gr.Dropdown(choices, value="exact_cosine", label="Retrieval mode",
                                                     interactive=binary_supported)
                    display_mode = gr.Radio([("Images", "图片"), ("Titles", "标题")],
                                            value="图片", label="Query display")
                    protocol_selector = gr.Radio([("Medium (M)", "medium"), ("Hard (H)", "hard")],
                                                 value="hard", label="Relevance protocol")
            with gr.Row():
                with gr.Column(min_width=320):
                    query = gr.Image(type="pil", label="Query image", height=340)
                    button = gr.Button("Search Top-10", variant="primary")
                with gr.Column(min_width=320):
                    with gr.Group():
                        stats = gr.Markdown(idle_stats(self.dataset.name), elem_id="retrieval-summary")
            example_views = {}
            with gr.Accordion("Official query examples", open=True):
                gr.Markdown("Select an example to fill the query above. Use **Images / Titles** to switch views; six queries are shown per page.")
                for name in DATASETS:
                    dataset, _, _ = self._dataset_data(name)
                    example_dir = self.root / "results" / "coursework" / "figures" / "demo_queries" / name
                    example_dir.mkdir(parents=True, exist_ok=True)
                    examples, labels = [], []
                    for index, image_name in enumerate(dataset.qimlist):
                        example = example_dir / f"{index:02d}_{image_name}.png"
                        dataset.image(index, query=True).save(example)
                        examples.append([str(example)])
                        labels.append(f"Query {index}: {image_name}")
                    for mode in ("图片", "标题"):
                        view = gr.Examples(examples, inputs=query,
                                           example_labels=labels if mode == "标题" else None,
                                           examples_per_page=6, cache_examples=False,
                                           visible=name == self.dataset.name and mode == "图片",
                                           label=f"{name} · {len(examples)} queries")
                        example_views[name, mode] = view.dataset

            gr.Markdown("### Retrieved images\nGreen = positive · red = negative · gray = ignored. Unrecognized uploads have no relevance borders.")
            gallery = gr.Gallery(label="Top-10 matches · cosine similarity", columns=5, height="auto",
                                 object_fit="contain", interactive=False)
            search_inputs = [query, dataset_selector, protocol_selector, retrieval_selector]
            search_event = button.click(on_search, inputs=search_inputs, outputs=[gallery, stats],
                                        concurrency_id="demo_search")

            def change_protocol(image, name, protocol, retrieval):
                return (on_search(image, name, protocol, retrieval) if image is not None
                        else (gr.update(value=[], label=gallery_label(retrieval)), idle_stats(name, retrieval)))

            protocol_event = protocol_selector.change(change_protocol, inputs=search_inputs,
                                                       outputs=[gallery, stats], concurrency_id="demo_search")
            retrieval_event = retrieval_selector.change(change_protocol, inputs=search_inputs,
                                                        outputs=[gallery, stats], concurrency_id="demo_search")

            def show_examples(name, mode):
                return [gr.update(visible=key == (name, mode)) for key in example_views]

            def change_dataset(name, mode, retrieval):
                return [None, gr.update(value=[], label=gallery_label(retrieval)),
                        idle_stats(name, retrieval), *show_examples(name, mode)]

            dataset_selector.change(change_dataset, inputs=[dataset_selector, display_mode, retrieval_selector],
                                    outputs=[query, gallery, stats, *example_views.values()],
                                    cancels=[search_event, protocol_event, retrieval_event], queue=False)
            display_mode.change(show_examples, inputs=[dataset_selector, display_mode],
                                outputs=list(example_views.values()), queue=False)
        return app
