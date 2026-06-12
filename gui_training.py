import customtkinter as ctk
import subprocess
import sys
import yaml
from pathlib import Path
import os
import datetime
import threading
import logging
from tkinter import filedialog

# ABSOLUTE ANCHOR: Find the folder where this script is located
BASE_DIR = Path(__file__).resolve().parent
TRAINING_DIR = BASE_DIR / "dbn_training"

# Unified results directory
RESULTS_DIR = BASE_DIR / "results" / "training_runs"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Logging Configuration: Saves to the root of training_runs to keep a continuous history
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(RESULTS_DIR / "training_logs.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)

# Base GUI settings
ctk.set_appearance_mode("System")  
ctk.set_default_color_theme("blue")  

class GroundeepTrainingGUI(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Main Window Configuration
        self.title("GROUNDEEP Training")
        self.geometry("750x850")
        self.grid_columnconfigure(0, weight=1)

        # ==========================================
        # SECTION 1: DATASET SELECTION
        self.frame_data = ctk.CTkFrame(self)
        self.frame_data.grid(row=0, column=0, padx=20, pady=15, sticky="ew")

        self.label_data = ctk.CTkLabel(self.frame_data, text="1. Dataset Configuration", font=ctk.CTkFont(size=16, weight="bold"))
        self.label_data.pack(pady=(10, 5))

        # Browse...
        self.browse_frame = ctk.CTkFrame(self.frame_data, fg_color="transparent")
        self.browse_frame.pack(fill="x", padx=10, pady=5)
        
        self.entry_path = ctk.CTkEntry(self.browse_frame, placeholder_text="No folder selected...", state="disabled")
        self.entry_path.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        self.browse_btn = ctk.CTkButton(self.browse_frame, text="Select Folder...", width=100, command=self.select_folder)
        self.browse_btn.pack(side="right")

        self.frame_dist = ctk.CTkFrame(self.frame_data, fg_color="transparent")
        self.frame_dist.pack(fill="x", padx=10, pady=5)
        
        self.label_dist = ctk.CTkLabel(self.frame_dist, text="Distribution:")
        self.label_dist.pack(side="left", padx=(0, 10))
        self.menu_dist = ctk.CTkOptionMenu(self.frame_dist, values=["uniform", "zipfian"])
        self.menu_dist.pack(side="left", padx=(0, 20))

        self.check_multimodal = ctk.CTkCheckBox(self.frame_dist, text="Multimodal Flag")
        self.check_multimodal.pack(side="left")

        # ==========================================
        # SECTION 2: ARCHITECTURE & HYPERPARAMETERS
        self.frame_arch = ctk.CTkFrame(self)
        self.frame_arch.grid(row=1, column=0, padx=20, pady=15, sticky="ew")

        self.label_arch = ctk.CTkLabel(self.frame_arch, text="2. Architecture & Hyperparameters", font=ctk.CTkFont(size=16, weight="bold"))
        self.label_arch.pack(pady=(10, 5))

        # Layers
        self.frame_layers = ctk.CTkFrame(self.frame_arch, fg_color="transparent")
        self.frame_layers.pack(fill="x", padx=10, pady=5)
        self.label_layers = ctk.CTkLabel(self.frame_layers, text="Layer Sizes (comma separated):")
        self.label_layers.pack(side="left", padx=(0, 10))
        self.entry_layers = ctk.CTkEntry(self.frame_layers, placeholder_text="e.g. 10000, 1500, 1500", width=250)
        self.entry_layers.pack(side="left", fill="x", expand=True)

        # Hyperparameters Grid
        self.frame_hyper = ctk.CTkFrame(self.frame_arch, fg_color="transparent")
        self.frame_hyper.pack(fill="x", padx=10, pady=10)
        
        # Row 1
        self.entry_lr = ctk.CTkEntry(self.frame_hyper, placeholder_text="Learning Rate (0.1)")
        self.entry_lr.grid(row=0, column=0, padx=5, pady=5, sticky="ew")
        
        self.entry_wp = ctk.CTkEntry(self.frame_hyper, placeholder_text="Weight Penalty (0.0002)")
        self.entry_wp.grid(row=0, column=1, padx=5, pady=5, sticky="ew")

        self.entry_epochs = ctk.CTkEntry(self.frame_hyper, placeholder_text="Epochs (100)")
        self.entry_epochs.grid(row=0, column=2, padx=5, pady=5, sticky="ew")

        # Row 2
        self.entry_im = ctk.CTkEntry(self.frame_hyper, placeholder_text="Init Momentum (0.5)")
        self.entry_im.grid(row=1, column=0, padx=5, pady=5, sticky="ew")
        
        self.entry_fm = ctk.CTkEntry(self.frame_hyper, placeholder_text="Final Momentum (0.95)")
        self.entry_fm.grid(row=1, column=1, padx=5, pady=5, sticky="ew")
        
        self.entry_batch = ctk.CTkEntry(self.frame_hyper, placeholder_text="Batch Size (128)")
        self.entry_batch.grid(row=1, column=2, padx=5, pady=5, sticky="ew")

        # Row 3
        self.entry_cdk = ctk.CTkEntry(self.frame_hyper, placeholder_text="CD_k (1)")
        self.entry_cdk.grid(row=2, column=0, padx=5, pady=5, sticky="ew")
        self.frame_hyper.grid_columnconfigure((0, 1, 2), weight=1)

        # ==========================================
        # SECTION 3: SPARSITY & SAVING
        self.frame_misc = ctk.CTkFrame(self)
        self.frame_misc.grid(row=2, column=0, padx=20, pady=15, sticky="ew")
        
        self.label_misc = ctk.CTkLabel(self.frame_misc, text="3. Sparsity & Output", font=ctk.CTkFont(size=16, weight="bold"))
        self.label_misc.pack(pady=(10, 5))

        self.frame_sparsity = ctk.CTkFrame(self.frame_misc, fg_color="transparent")
        self.frame_sparsity.pack(fill="x", padx=10, pady=5)
        self.check_sparsity = ctk.CTkCheckBox(self.frame_sparsity, text="Enable Sparsity")
        self.check_sparsity.pack(side="left", padx=(0, 20))
        self.entry_sparsity_factor = ctk.CTkEntry(self.frame_sparsity, placeholder_text="Sparsity Factor (0.1)")
        self.entry_sparsity_factor.pack(side="left")

        self.frame_save = ctk.CTkFrame(self.frame_misc, fg_color="transparent")
        self.frame_save.pack(fill="x", padx=10, pady=10)
        self.entry_savename = ctk.CTkEntry(self.frame_save, placeholder_text="Save Name (e.g. model_run_1)", width=200)
        self.entry_savename.pack(side="left", fill="x", expand=True, padx=(0, 20))

        # Dynamic WandB Checkbox
        self.check_wandb = ctk.CTkCheckBox(self.frame_save, text="Log to WandB")
        self.check_wandb.pack(side="right")
        self.check_wandb.select()

        # ==========================================
        # Execution Button (START TRAINING)
        self.start_btn = ctk.CTkButton(self, text="START TRAINING", height=50, fg_color="crimson", hover_color="#5c0000", font=ctk.CTkFont(size=14, weight="bold"), command=self.run_training_pipeline)
        self.start_btn.grid(row=3, column=0, padx=20, pady=20, sticky="ew")

    # ==========================================
    #   BACKEND LOGIC
    # ==========================================
    
    def select_folder(self):
        folder = filedialog.askdirectory(title="Select Dataset Folder")
        if folder:
            self.entry_path.configure(state="normal")
            self.entry_path.delete(0, "end")
            self.entry_path.insert(0, folder)
            self.entry_path.configure(state="disabled")
            logging.info(f"Selected folder: {folder}")

    def safe_parse_float(self, entry_widget, default_val):
        val = entry_widget.get().strip()
        if not val: return default_val
        try: return float(val)
        except ValueError:
            logging.warning(f"Invalid value for {entry_widget._placeholder_text}. Using default: {default_val}")
            return default_val

    def safe_parse_int(self, entry_widget, default_val):
        val = entry_widget.get().strip()
        if not val: return default_val
        try: return int(val)
        except ValueError:
            logging.warning(f"Invalid value for {entry_widget._placeholder_text}. Using default: {default_val}")
            return default_val

    def _run_worker(self, yaml_path, output_folder, use_wandb):
        absolute_yaml = yaml_path.resolve().as_posix()
        command = [sys.executable, "src/main_scripts/train.py", "--config", absolute_yaml]
        logging.info("Starting training process...")
        
        modified_env = os.environ.copy()
        if not use_wandb:
            modified_env["WANDB_MODE"] = "disabled"
            logging.info("WandB disabled by user. Tracking completely turned off.")
        else:
            logging.info("WandB enabled. Syncing metrics to the cloud.")

        try:
            # Execution from the training subdirectory to maintain relative paths
            subprocess.run(command, check=True, cwd=TRAINING_DIR, env=modified_env)
            logging.info(f"[SUCCESS] Training completed! Results in '{output_folder.as_posix()}'")
        except subprocess.CalledProcessError as e:
            logging.error(f"[FATAL ERROR] Training process failed: {e}")
        finally:
            self.after(0, self.restore_interface)

    def restore_interface(self):
        self.start_btn.configure(state="normal", text="START TRAINING")
        self.browse_btn.configure(state="normal")

    def run_training_pipeline(self):
        selected_folder = self.entry_path.get()
        if not selected_folder or selected_folder == "No folder selected...":
            logging.error("You must select a folder first (Browse...).")
            return

        dir_path = Path(selected_folder)
        npz_files = list(dir_path.glob("*.npz"))
        
        if not npz_files:
            logging.error(f"[FATAL ERROR] No .npz files found in folder: {dir_path}")
            return
            
        dataset_name = npz_files[0].name
        if len(npz_files) > 1:
            logging.warning(f"Found {len(npz_files)} .npz files. Automatically selected: {dataset_name}")

        layers_str = self.entry_layers.get().strip()
        if not layers_str:
            layers_list = [10000, 1500, 1500]
        else:
            try:
                layers_list = [int(x.strip()) for x in layers_str.split(',')]
            except ValueError:
                logging.error("[FATAL ERROR] Invalid layer format. Use comma-separated numbers (e.g., 10000, 1500).")
                return

        # Create unique timestamped output directory
        output_folder = RESULTS_DIR / f"training_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        output_folder.mkdir(parents=True, exist_ok=True)

        config_data = {
            "algorithm": 'i',
            "dataset_path": dir_path.as_posix(),
            "dataset_name": dataset_name,
            "dataset_distribution": self.menu_dist.get(),
            "multimodal_flag": bool(self.check_multimodal.get()),
            "num_workers": 0,
            "layer_sizes_list": [layers_list],
            "learning_rate": self.safe_parse_float(self.entry_lr, 0.1),
            "weight_penalty": self.safe_parse_float(self.entry_wp, 0.0002),
            "init_momentum": self.safe_parse_float(self.entry_im, 0.5),
            "final_momentum": self.safe_parse_float(self.entry_fm, 0.95),
            "cd_k": self.safe_parse_int(self.entry_cdk, 1),
            "epochs": self.safe_parse_int(self.entry_epochs, 100),
            "batch_size": self.safe_parse_int(self.entry_batch, 128),
            "sparsity": bool(self.check_sparsity.get()),
            "sparsity_factor": self.safe_parse_float(self.entry_sparsity_factor, 0.1),
            "save_path": output_folder.as_posix(),
            "save_name": self.entry_savename.get().strip() or f"model_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        }

        config_file = output_folder / "training_config.yaml"
        
        try:
            with open(config_file, "w", encoding="utf-8") as f:
                yaml.dump(config_data, f, default_flow_style=False, sort_keys=False)
            logging.info(f"[OK] Config file generated inside results: {config_file.name}")
        except Exception as e:
            logging.error(f"[FATAL ERROR] Could not write YAML file: {e}")
            return

        wandb_enabled = bool(self.check_wandb.get())

        # Global Lock: Freeze buttons during calculation
        self.start_btn.configure(state="disabled", text="Training in progress... (Check Terminal)")
        self.browse_btn.configure(state="disabled")
        
        thread = threading.Thread(target=self._run_worker, args=(config_file, output_folder, wandb_enabled), daemon=True)
        thread.start()

if __name__ == "__main__":
    app = GroundeepTrainingGUI()
    app.mainloop()