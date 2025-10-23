# Training Data

Place your PDF files in this directory for training.

## Instructions

1. **Add your PDF files here** (subdirectories are supported)
2. The training script will automatically:
   - Extract text from all PDFs
   - Split into training examples
   - Create train/validation split

## Supported Formats

- PDF files (.pdf)
- Text-based PDFs (not scanned images)

## Example Structure

```
data/
├── manual1.pdf
├── manual2.pdf
├── procedures/
│   ├── safety.pdf
│   └── maintenance.pdf
└── specifications/
    └── equipment.pdf
```

## Tips

- **More data = better results**: Aim for at least 10-20 PDFs
- **Quality matters**: Ensure PDFs contain relevant, high-quality text
- **Remove sensitive info**: Clean data before training
- **Organize logically**: Use subdirectories for different document types
- **Check readability**: Make sure PDFs are text-based, not scanned images

## What Happens During Training

The pipeline will:
1. Find all PDF files recursively in this directory
2. Extract text from each PDF
3. Split long documents into smaller chunks
4. Create training examples with instruction-following format
5. Split into training (90%) and validation (10%) sets

## Minimum Requirements

- At least 1 PDF file (though more is better)
- Files should be readable and contain text
- Total recommended: 10+ PDFs with substantial content

## Need Sample Data?

If you don't have training data yet, you can:
- Use technical documentation from your domain
- Convert other document formats to PDF
- Scrape relevant web pages and convert to PDF
- Use publicly available documentation

## Troubleshooting

### "No PDF files found"
- Ensure files are in this directory
- Check file extensions are `.pdf`
- Verify subdirectories if used

### "Failed to extract text"
- Check if PDFs are text-based (not images)
- Try opening PDFs to verify they're not corrupted
- Consider using OCR for scanned documents

### "Not enough training data"
- Minimum: 1 PDF (for testing)
- Recommended: 10+ PDFs
- Ideal: 50+ PDFs for production use

---

**Ready to train?** Run: `python train.py`
