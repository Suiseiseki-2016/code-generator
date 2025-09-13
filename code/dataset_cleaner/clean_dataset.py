#!/usr/bin/env python3
"""
Dataset Cleaner for Solution Datasets

This script cleans the solution dataset by removing:
- Timestamps from filenames and metadata
- Redundant processing information
- Meaningless comments and artifacts
- Duplicate content
- Unnecessary metadata fields

Usage:
    python clean_dataset.py [--input-dir INPUT_DIR] [--output-dir OUTPUT_DIR] [--dry-run]
"""

import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Optional
import argparse
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DatasetCleaner:
    """Main class for cleaning solution datasets."""
    
    def __init__(self, input_dir: str, output_dir: str, dry_run: bool = False):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.dry_run = dry_run
        
        # Patterns for cleaning
        self.timestamp_pattern = re.compile(r'_\d{8}_\d{6}')
        self.meaningless_comment_pattern = re.compile(r'//\.+')
        self.redundant_title_pattern = re.compile(r'^(Разбор задач|Codeforces|Code)\s+.*?-\s*(Codeforces|Code)\s*-\s*(Code\s*\d+)?$')
        
        # Statistics
        self.stats = {
            'files_processed': 0,
            'files_cleaned': 0,
            'problems_cleaned': 0,
            'solutions_cleaned': 0,
            'bytes_saved': 0
        }
    
    def clean_timestamp_from_filename(self, filename: str) -> str:
        """Remove timestamp from filename."""
        return self.timestamp_pattern.sub('', filename)
    
    def clean_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Clean metadata by removing timestamps and processing info."""
        cleaned = {}
        
        # Keep only essential metadata
        essential_fields = [
            'batch_number', 'batch_size', 'problems_in_batch', 
            'total_processed', 'format', 'total_problems', 'total_batches'
        ]
        
        for field in essential_fields:
            if field in metadata:
                cleaned[field] = metadata[field]
        
        # Add cleaned creation time without microseconds
        if 'created_at' in metadata:
            try:
                # Parse and reformat timestamp
                dt = datetime.fromisoformat(metadata['created_at'].replace('Z', '+00:00'))
                cleaned['created_at'] = dt.strftime('%Y-%m-%d %H:%M:%S')
            except:
                cleaned['created_at'] = '2025-08-28 00:00:00'
        
        return cleaned
    
    def clean_code_content(self, code: str) -> str:
        """Clean code content by removing meaningless comments and artifacts."""
        if not isinstance(code, str):
            return code
            
        lines = code.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # Remove meaningless comments
            if self.meaningless_comment_pattern.search(line):
                continue
            
            # Remove lines that are just whitespace and comments
            if line.strip() and not line.strip().startswith('//') and not line.strip().startswith('#'):
                cleaned_lines.append(line)
            elif line.strip().startswith('//') and len(line.strip()) > 10:  # Keep meaningful comments
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    
    def clean_solution(self, solution: Dict[str, Any]) -> Dict[str, Any]:
        """Clean a single solution."""
        cleaned = {}
        
        # Keep essential fields
        essential_fields = ['title', 'content', 'author', 'url']
        for field in essential_fields:
            if field in solution:
                cleaned[field] = solution[field]
        
        # Clean content
        if 'content' in solution:
            cleaned['content'] = self.clean_code_content(solution['content'])
        
        # Remove AI judgment metadata (not useful for training)
        if 'ai_judgment' in solution:
            # Keep only essential judgment info
            judgment = solution['ai_judgment']
            cleaned['ai_judgment'] = {
                'is_solution': judgment.get('is_solution', False),
                'is_relevant': judgment.get('is_relevant', False)
            }
        
        # Keep content length for reference
        if 'content_length' in solution:
            cleaned['content_length'] = solution['content_length']
        
        return cleaned
    
    def clean_problem(self, problem: Dict[str, Any]) -> Dict[str, Any]:
        """Clean a single problem."""
        cleaned = {}
        
        # Keep essential problem fields
        essential_fields = [
            'problem_id', 'title', 'difficulty', 'category', 
            'time_limit', 'memory_limit', 'input_spec', 
            'output_spec', 'sample_tests', 'description'
        ]
        
        for field in essential_fields:
            if field in problem:
                cleaned[field] = problem[field]
        
        # Clean solutions
        if 'solutions' in problem:
            cleaned_solutions = []
            for solution in problem['solutions']:
                cleaned_solution = self.clean_solution(solution)
                if cleaned_solution:  # Only keep non-empty solutions
                    cleaned_solutions.append(cleaned_solution)
            cleaned['solutions'] = cleaned_solutions
            self.stats['solutions_cleaned'] += len(cleaned_solutions)
        
        # Explicitly exclude code_examples to simplify the dataset structure
        # Note: code_examples field is intentionally omitted - do not include it
        
        # Clean code files (keep only essential parts)
        if 'code_files' in problem:
            code_files = problem['code_files']
            cleaned_code_files = {}
            
            for file_type, file_data in code_files.items():
                if isinstance(file_data, dict) and 'code' in file_data:
                    cleaned_code_files[file_type] = {
                        'code': self.clean_code_content(file_data['code']),
                        'language': file_data.get('language', 'Unknown'),
                        'type': file_data.get('type', file_type)
                    }
            
            if cleaned_code_files:
                cleaned['code_files'] = cleaned_code_files
        
        return cleaned
    
    def clean_batch_file(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """Clean a batch file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            cleaned_data = {}
            
            # Clean metadata
            if 'metadata' in data:
                cleaned_data['metadata'] = self.clean_metadata(data['metadata'])
            
            # Clean problems
            if 'problems' in data:
                cleaned_problems = []
                for problem in data['problems']:
                    cleaned_problem = self.clean_problem(problem)
                    if cleaned_problem:  # Only keep non-empty problems
                        cleaned_problems.append(cleaned_problem)
                        self.stats['problems_cleaned'] += 1
                
                cleaned_data['problems'] = cleaned_problems
            
            # Clean batches info (for index files)
            if 'batches' in data:
                cleaned_batches = []
                for batch in data['batches']:
                    cleaned_batch = {
                        'batch_number': batch.get('batch_number'),
                        'filename': self.clean_timestamp_from_filename(batch.get('filename', '')),
                        'problem_count': batch.get('problem_count')
                    }
                    cleaned_batches.append(cleaned_batch)
                cleaned_data['batches'] = cleaned_batches
            
            return cleaned_data
            
        except Exception as e:
            logger.error(f"Error cleaning file {file_path}: {e}")
            return None
    
    def clean_file(self, input_path: Path, output_path: Path) -> bool:
        """Clean a single file."""
        try:
            # Clean the file content
            cleaned_data = self.clean_batch_file(input_path)
            
            if cleaned_data is None:
                return False
            
            if not self.dry_run:
                # Create output directory if it doesn't exist
                output_path.parent.mkdir(parents=True, exist_ok=True)
                
                # Write cleaned data
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(cleaned_data, f, ensure_ascii=False, indent=2)
            
            # Calculate size difference
            original_size = input_path.stat().st_size
            if not self.dry_run:
                cleaned_size = output_path.stat().st_size
                self.stats['bytes_saved'] += original_size - cleaned_size
            
            self.stats['files_processed'] += 1
            self.stats['files_cleaned'] += 1
            
            logger.info(f"Cleaned: {input_path.name} -> {output_path.name}")
            return True
            
        except Exception as e:
            logger.error(f"Error processing file {input_path}: {e}")
            return False
    
    def clean_dataset(self) -> None:
        """Clean the entire dataset."""
        logger.info(f"Starting dataset cleaning...")
        logger.info(f"Input directory: {self.input_dir}")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Dry run: {self.dry_run}")
        
        if not self.input_dir.exists():
            logger.error(f"Input directory does not exist: {self.input_dir}")
            return
        
        # Process JSON files
        json_files = list(self.input_dir.glob("*.json"))
        
        for json_file in json_files:
            # Generate output filename
            cleaned_filename = self.clean_timestamp_from_filename(json_file.name)
            output_file = self.output_dir / cleaned_filename
            
            # Clean the file
            self.clean_file(json_file, output_file)
        
        # Copy non-JSON files (README, etc.)
        for file_path in self.input_dir.iterdir():
            if file_path.is_file() and not file_path.name.endswith('.json'):
                output_file = self.output_dir / file_path.name
                if not self.dry_run:
                    shutil.copy2(file_path, output_file)
                logger.info(f"Copied: {file_path.name}")
        
        # Print statistics
        self.print_statistics()
    
    def print_statistics(self) -> None:
        """Print cleaning statistics."""
        logger.info("\n" + "="*50)
        logger.info("CLEANING STATISTICS")
        logger.info("="*50)
        logger.info(f"Files processed: {self.stats['files_processed']}")
        logger.info(f"Files cleaned: {self.stats['files_cleaned']}")
        logger.info(f"Problems cleaned: {self.stats['problems_cleaned']}")
        logger.info(f"Solutions cleaned: {self.stats['solutions_cleaned']}")
        logger.info(f"Bytes saved: {self.stats['bytes_saved']:,}")
        logger.info("="*50)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Clean solution dataset')
    parser.add_argument('--input-dir', default='dataset/solution_datasets', 
                       help='Input directory containing dataset files')
    parser.add_argument('--output-dir', default='dataset/solution_datasets_cleaned',
                       help='Output directory for cleaned files')
    parser.add_argument('--dry-run', action='store_true',
                       help='Perform a dry run without writing files')
    
    args = parser.parse_args()
    
    # Create cleaner instance
    cleaner = DatasetCleaner(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        dry_run=args.dry_run
    )
    
    # Clean the dataset
    cleaner.clean_dataset()


if __name__ == '__main__':
    main()
