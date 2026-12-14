# Fine-tuning on Kaggle (checkpoint B)

1. On <https://www.kaggle.com/code>, click **New Notebook**, then **File > Import Notebook** and upload
   `kaggle/finetune_e5_sujet.py`.
2. In the right-hand panel, under **Settings**: set **Accelerator** to **GPU T4 x2** and switch
   **Internet** to **On** (both need a phone-verified account).
3. In the second cell, remove the leading `# ` of the `!pip install` line.
4. Click **Run All**. The run stops on an assertion if the data does not match the local preparation.
5. When it ends, download `output/e5-small-sujet-ft.zip` from the **Output** panel.
6. Unzip it into `artifacts/models/e5-small-sujet-ft/` (that folder must contain `modules.json`):

```powershell
Expand-Archive -Path $HOME\Downloads\e5-small-sujet-ft.zip -DestinationPath artifacts\models\e5-small-sujet-ft
```

If the GPU runs out of memory, lower `BATCH_SIZE` (64 by default), restart the session and run again.
