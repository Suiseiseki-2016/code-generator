from datasets import load_dataset
import json
import glob
import os

# Load dataset
dataset = load_dataset("ByteDance-Seed/Code-Contests-Plus")
train_data = dataset["train"]

# Create std_dataset directory if it doesn't exist
std_dataset_dir = './std_dataset'
os.makedirs(std_dataset_dir, exist_ok=True)

def parse_invalid_json(content):
    """Parse invalid JSON format like [{content}][{content}]"""
    # Split the content by ']['
    parts = content.split(']\n[')
    # Process each part to make it a valid JSON array
    json_objects = []
    for i, part in enumerate(parts):
        if i == 0:
            part = part + ']'  # First part needs closing bracket
        elif i == len(parts) - 1:
            part = '[' + part  # Last part needs opening bracket
        else:
            part = '[' + part + ']'  # Middle parts need both
        
        try:
            data = json.loads(part)
            json_objects.extend(data)
        except json.JSONDecodeError as e:
            print(f"Error parsing part {i}: {e}")
    return json_objects

batch_count = 0
problem_count = 0
for file_path in glob.glob('./dataset/processed_solutions_batch_*.json'):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            file_content = file.read().strip()
            
            # Parse the invalid JSON format
            solutions_data = parse_invalid_json(file_content)
            
    except Exception as e:
        print(f"Error loading file {file_path}: {e}")
        continue
    
    # Process each problem
    for problem in solutions_data[:]:
        problem_id = problem.get("problem_id", "N/A")
        if "/" in problem_id:
            problem_id = problem_id.replace("/", "_")
        
        # Search in dataset
        for item in train_data:
            if item.get("id") == problem_id:
                # Add standard solution if available
                if "correct_submissions" in item and item["correct_submissions"]:
                    if "code_files" not in problem:
                        problem["code_files"] = {}
                    for solution in item["correct_submissions"]:
                        if solution.get("language") == "cpp":
                            problem["code_files"]["standard_solution"] = solution
                            print(f"Added standard_solution for problem {problem_id}: {solution}")
                            break
                
                # Add generator_cmd if available
                if "generator_cmd" in item and item["generator_cmd"]:
                    if "code_files" not in problem:
                        problem["code_files"] = {}
                    problem["code_files"]["generator_cmd"] = item["generator_cmd"]
                    print(f"Added generator_cmd for problem {problem_id}: {item["generator_cmd"]}")
                
                break  # Found the match, move to next problem
        
        # Filter solutions
        if "solution" in problem and problem["solution"]:
            solutions = problem["solution"]
            longest_solution = max(solutions, key=lambda x: len(x))
            if len(longest_solution) >= 50:
                problem["solution"] = [longest_solution]
                print(f"Selected longest solution for problem {problem_id}")
            else:
                solutions_data.remove(problem)
                print(f"Removed problem {problem_id} due to short solution")
                continue  # Skip saving if problem is removed
        
        # Save problems in batches
        problem_count += 1
        
        # Initialize batch list if it's a new batch
        if problem_count == 1:
            current_batch = []
        
        # Add problem to current batch
        current_batch.append(problem)
        
        # Save batch if it's full or it's the last problem
        if problem_count >= 100 or problem == solutions_data[-1]:
            output_file_path = os.path.join(std_dataset_dir, f'processed_solutions_batch_{batch_count}.json')
            with open(output_file_path, 'w', encoding='utf-8') as file:
                json.dump(current_batch, file, ensure_ascii=False, indent=4)
            print(f"Saved batch {batch_count} with {len(current_batch)} problems to {output_file_path}")
            
            # Reset for next batch
            if problem_count >= 100:
                batch_count += 1
                problem_count = 0
