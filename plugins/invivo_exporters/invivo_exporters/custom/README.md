# Custom User Exporters (`~/.phy/invivo_exporters/custom/`)

Drop any `*.py` file (not starting with `_`) into this directory to add a new export
format to both the Phy 2.1 **Export Curated Results...** (`Ctrl+Shift+E`) dialog and
the `nf-ephys export` / `export_phy_results.py` CLI.

## Example Template

```python
from pathlib import Path
from invivo_exporters.base import BaseExporter, CuratedDataset, ExportArtifact, ExportOptions


class MyLabJsonExporter(BaseExporter):
    id = "my_lab_json"
    display_name = "My Lab JSON Summary"
    category = "Custom"
    official_library = "stdlib json"
    description = "Writes a compact JSON summary of curated units."
    required_modules = ()

    def export(self, dataset: CuratedDataset, out_dir: Path, options: ExportOptions) -> ExportArtifact:
        out_path = out_dir / "my_lab_summary.json"
        out_path.write_text(dataset.unit_table.to_json(orient="records", indent=2), encoding="utf-8")
        return ExportArtifact(
            exporter_id=self.id,
            display_name=self.display_name,
            paths=[str(out_path)],
            message=f"Exported {len(dataset.unit_ids)} unit(s).",
        )
```
