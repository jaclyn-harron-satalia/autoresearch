import os
import argparse
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

def create_parquet_from_csv(csv_path, text_column, output_path):
    """
    Reads a CSV file, extracts a specified text column, and creates a Parquet file.

    :param csv_path: Path to the input CSV file.
    :param text_column: The name of the column containing the text data.
    :param output_path: The path to save the output Parquet file.
    """
    df = pd.read_csv(csv_path)
    
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found in the CSV file.")
    
    # Create a new DataFrame with just the text column, renamed to "text"
    text_df = pd.DataFrame({'text': df[text_column]})
    
    table = pa.Table.from_pandas(text_df)

    # Ensure parent directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    pq.write_table(table, output_path)
    print(f"Successfully created Parquet file at: {output_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert a CSV column to a Parquet file.')
    parser.add_argument('csv_path', help='Path to the input CSV file.')
    parser.add_argument('--text_column', required=True, help='Name of the column containing the text data.')
    parser.add_argument('--output_path', required=True, help='Path to save the output Parquet file.')
    args = parser.parse_args()

    create_parquet_from_csv(args.csv_path, args.text_column, args.output_path)
