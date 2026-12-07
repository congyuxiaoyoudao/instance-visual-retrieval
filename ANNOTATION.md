# Failure annotation

Run the following command:

```bash
.venv/bin/python -m instance_retrieval.annotate --port 17862
```

Open http://127.0.0.1:17862. Filter by dataset, model, or review status. Compare the query crop, selected negative, reference positive, and labeled Top-10 results. Choose one primary reason, write a short English explanation, then click **Save & next**. Save edits before navigating.

Each row represents a query–result–model pair. Saving updates `results/coursework/failure_annotations.csv` and `E3_error_categories.csv`, which the notebook's existing failure summary uses. Categories describe possible causes inferred from images; use `other` when uncertain. Counts apply only to the selected failure queries. An `annotation` label records a suspected annotation issue and does not change benchmark ground truth.

![annotation](assets/annotation.png)