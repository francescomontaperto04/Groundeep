import customtkinter as ctk
import subprocess
import sys
import yaml
from pathlib import Path
import os
import datetime
import threading
import logging
import re

# ABSOLUTE ANCHOR: Find the folder where this script is located
BASE_DIR = Path(__file__).resolve().parent
ANALYSIS_DIR = BASE_DIR / "numerical_analysis"

# Unified results directory
RESULTS_DIR = BASE_DIR / "results" / "analysis_runs"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Logging Configuration: Saves to "results/analysis_runs"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(RESULTS_DIR / "analysis_logs.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)

# Base GUI settings
ctk.set_appearance_mode("System")  
ctk.set_default_color_theme("blue")  

class GroundeepGUI(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("GROUNDEEP Analysis")
        self.geometry("700x820")
        self.grid_columnconfigure(0, weight=1)

        # ==========================================
        # SECTION 1: EXECUTION MODE (Demo)
        self.frame_demo = ctk.CTkFrame(self)
        self.frame_demo.grid(row=0, column=0, padx=20, pady=20, sticky="ew")
        
        self.label_demo = ctk.CTkLabel(self.frame_demo, text="1. Quick Demo (Demo Assets)", font=ctk.CTkFont(size=16, weight="bold"))
        self.label_demo.pack(pady=(10, 5))
        
        self.btn_demo = ctk.CTkButton(self.frame_demo, text="Launch Quick Demo", fg_color="green", hover_color="darkgreen", command=self.run_demo)
        self.btn_demo.pack(pady=(5, 10))

        # ==========================================
        # SECTION 2: DATA SELECTION (Real Data)
        self.frame_data = ctk.CTkFrame(self)
        self.frame_data.grid(row=1, column=0, padx=20, pady=10, sticky="ew")

        self.label_data = ctk.CTkLabel(self.frame_data, text="2. Real Data Selection", font=ctk.CTkFont(size=16, weight="bold"))
        self.label_data.pack(pady=(10, 5))

        self.browse_frame = ctk.CTkFrame(self.frame_data, fg_color="transparent")
        self.browse_frame.pack(fill="x", padx=10, pady=5)
        
        self.entry_path = ctk.CTkEntry(self.browse_frame, placeholder_text="No folder selected...", state="disabled")
        self.entry_path.pack(side="left", fill="x", expand=True, padx=(0, 10))
        
        self.browse_btn = ctk.CTkButton(self.browse_frame, text="Select Folder...", width=100, command=self.select_folder)
        self.browse_btn.pack(side="right")

        self.frame_model = ctk.CTkFrame(self.frame_data, fg_color="transparent")
        self.frame_model.pack(fill="x", padx=10, pady=10)

        self.entry_architecture = ctk.CTkEntry(self.frame_model, placeholder_text="Arch Name (e.g., iDBN_1500_500)")
        self.entry_architecture.pack(side="left", fill="x", expand=True, padx=(0, 10))

        # ==========================================
        # SECTION 3: ANALYSIS CONFIGURATION
        self.frame_analysis = ctk.CTkFrame(self)
        self.frame_analysis.grid(row=2, column=0, padx=20, pady=10, sticky="ew")

        self.label_analysis = ctk.CTkLabel(self.frame_analysis, text="3. Analysis Configuration", font=ctk.CTkFont(size=16, weight="bold"))
        self.label_analysis.pack(pady=(10, 10))

        self.frame_settings = ctk.CTkFrame(self.frame_analysis, fg_color="transparent")
        self.frame_settings.pack(fill="x", padx=10, pady=5)

        self.menu_layers = ctk.CTkOptionMenu(self.frame_settings, values=["top", "all"])
        self.menu_layers.pack(side="left", padx=(0, 10))

        self.entry_seed = ctk.CTkEntry(self.frame_settings, width=80, placeholder_text="Seed: 42")
        self.entry_seed.pack(side="left", padx=(0, 10))

        self.check_wandb = ctk.CTkCheckBox(self.frame_settings, text="Log to WandB")
        self.check_wandb.pack(side="right")

        self.label_modules = ctk.CTkLabel(self.frame_analysis, text="Active Modules & Hyperparameters")
        self.label_modules.pack(anchor="w", padx=10, pady=(10, 0))

        self.frame_probing = ctk.CTkFrame(self.frame_analysis, fg_color="transparent")
        self.frame_probing.pack(fill="x", padx=20, pady=2)
        self.check_probing = ctk.CTkCheckBox(self.frame_probing, text="Probing Analysis")
        self.check_probing.pack(side="left")
        self.entry_bins = ctk.CTkEntry(self.frame_probing, width=70, placeholder_text="Bins: 5")
        self.entry_bins.pack(side="left", padx=(15, 0))
        self.menu_probing_layer = ctk.CTkOptionMenu(self.frame_probing, width=90, values=["top", "all"])
        self.menu_probing_layer.pack(side="left", padx=(10, 0))

        self.check_powerlaw = ctk.CTkCheckBox(self.frame_analysis, text="Powerlaw")
        self.check_powerlaw.pack(anchor="w", padx=20, pady=5)

        self.frame_rsa = ctk.CTkFrame(self.frame_analysis, fg_color="transparent")
        self.frame_rsa.pack(fill="x", padx=20, pady=2)
        self.check_rsa = ctk.CTkCheckBox(self.frame_rsa, text="RSA Analysis")
        self.check_rsa.pack(side="left")
        self.menu_metric = ctk.CTkOptionMenu(self.frame_rsa, width=100, values=["cosine", "euclidean", "correlation"])
        self.menu_metric.pack(side="left", padx=(15, 0))

        self.check_geometric = ctk.CTkCheckBox(self.frame_analysis, text="Geometric Analysis (Confounders)")
        self.check_geometric.pack(anchor="w", padx=20, pady=5)

        self.check_behavioral = ctk.CTkCheckBox(self.frame_analysis, text="Behavioral Suite (Requires .mat files)")
        self.check_behavioral.pack(anchor="w", padx=20, pady=5)

        # ==========================================
        # Execution Button
        self.start_btn = ctk.CTkButton(self, text="START ANALYSIS", height=50, font=ctk.CTkFont(size=14, weight="bold"), command=self.run_actual_analysis)
        self.start_btn.grid(row=3, column=0, padx=20, pady=20, sticky="ew")

    # ==========================================
    #   BACKEND LOGIC
    # ==========================================
    
    def run_subprocess_pipeline(self, yaml_path, output_folder, task_name="Analysis"):
        # Recursive dynamic search for run_pipeline.py inside the module folder
        file_trovati = list(ANALYSIS_DIR.rglob("run_pipeline.py"))
        
        if file_trovati:
            percorso_file_script = file_trovati[0]
            logging.info(f"[OK] Pipeline script detected at: {percorso_file_script.as_posix()}")
        else:
            logging.warning("[WARNING] Cannot find 'run_pipeline.py' automatically.")
            scelta = ctk.filedialog.askopenfilename(
                title="Manually select the 'run_pipeline.py' file of the pipeline",
                filetypes=[("Python Files", "*.py")]
            )
            if not scelta:
                logging.error("[FATAL ERROR] Execution aborted: missing activation file.")
                return
            percorso_file_script = Path(scelta)

        command = [
            sys.executable, percorso_file_script.as_posix(),
            "--config", yaml_path.as_posix()
        ]
        
        logging.info(f"Run Pipeline for {task_name}...")
        
        modified_env = os.environ.copy()
        modified_env["PYTHONIOENCODING"] = "utf-8"
        
        # Inject both BASE_DIR and the modules folder into PYTHONPATH.
        # This resolves the search for both 'numerical_analysis' and 'groundeep_analysis'.
        alias_path = BASE_DIR.as_posix()
        if "PYTHONPATH" in modified_env:
            modified_env["PYTHONPATH"] = alias_path + os.pathsep + modified_env["PYTHONPATH"]
        else:
            modified_env["PYTHONPATH"] = alias_path
        
        try:
            # Execute hooked to BASE_DIR to avoid corrupting relative path resolution
            subprocess.run(command, check=True, env=modified_env, cwd=BASE_DIR)
            logging.info(f"[SUCCESS] {task_name} completed! Results in '{output_folder.as_posix()}'.")
        except subprocess.CalledProcessError:
            logging.error(f"Pipeline for {task_name} stopped. Check the logs!")

    def _run_worker(self, yaml_path, output_folder, task_name, button, original_text):
        self.run_subprocess_pipeline(yaml_path, output_folder, task_name)
        self.after(0, self.restore_interface, button, original_text)

    def restore_interface(self, button, original_text):
        button.configure(text=original_text)
        self.btn_demo.configure(state="normal")
        self.start_btn.configure(state="normal")

    def run_demo(self):
        logging.info("Quick Demo: Generating & Analyzing Toy Data...")
        
        # Dynamically search for the bootstrap script for safety
        bootstrap_trovati = list(ANALYSIS_DIR.rglob("bootstrap_assets.py"))
        if bootstrap_trovati:
            script_path = bootstrap_trovati[0]
        else:
            script_path = ANALYSIS_DIR / "examples" / "bootstrap_assets.py"
            
        if not script_path.exists():
            logging.error(f"[FATAL ERROR] Script not found at: {script_path}")
            return
            
        generation_command = [sys.executable, str(script_path)]
        
        # Force the environment for the bootstrap script if necessary
        modified_env = os.environ.copy()
        modified_env["PYTHONPATH"] = BASE_DIR.as_posix()
        
        try:
            logging.info(f"Executing {script_path.name}...")
            subprocess.run(generation_command, check=True, cwd=BASE_DIR, env=modified_env)
            logging.info("[OK] Generation done. 'toy_assets' directory ready")
        except subprocess.CalledProcessError as e:
            logging.error(f"bootstrap_assets.py failed with error: {e}")
            return

        toy_folder = BASE_DIR / "toy_assets"
        output_folder = RESULTS_DIR / f"demo_run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        config_demo = {
            "seed": 42,
            "use_wandb": False,
            "output_root": output_folder.as_posix(),
            "layers": "top",
            "probing": {"enabled": True, "layers": ["top"], "n_bins": 5},
            "rsa": {"enabled": True, "metric": "cosine"},
            "powerlaw": {"enabled": False},
            "pca_geometry": {"enabled": False},
            "behavioral": {"enabled": False},
            "models": [
                {
                    "arch": "Toy_Model",
                    "distribution": "uniform",
                    "dataset_path": toy_folder.as_posix(), 
                    "dataset_name": "toy_dataset.npz", 
                    "model_uniform": (toy_folder / "toy_uniform_model.pkl").as_posix(),
                    "model_zipfian": (toy_folder / "toy_zipfian_model.pkl").as_posix()
                },
                {
                    "arch": "Toy_Model",
                    "distribution": "zipfian",
                    "dataset_path": toy_folder.as_posix(), 
                    "dataset_name": "toy_dataset.npz", 
                    "model_uniform": (toy_folder / "toy_uniform_model.pkl").as_posix(),
                    "model_zipfian": (toy_folder / "toy_zipfian_model.pkl").as_posix()
                }
            ]
        }

        # Saving configs inside the results folder to keep root clean
        demo_config_file = output_folder / "analysis_config_demo.yaml"
        try:
            with open(demo_config_file, "w", encoding="utf-8") as f:
                yaml.dump(config_demo, f, default_flow_style=False, sort_keys=False)
            logging.info(f"[OK] File '{demo_config_file.name}' generated.")
        except Exception as e:
            logging.error(f"[FATAL ERROR] Failed to write demo YAML: {e}")
            return
        
        self.btn_demo.configure(state="disabled", text="Demo running...")
        self.start_btn.configure(state="disabled")
        
        thread = threading.Thread(
            target=self._run_worker, 
            args=(demo_config_file, output_folder, "Quick Demo", self.btn_demo, "Launch Quick Demo"),
            daemon=True
        )
        thread.start()

    def select_folder(self):
        folder = ctk.filedialog.askdirectory(title="Select Models & Datasets Folder")
        if folder:
            self.entry_path.configure(state="normal")
            self.entry_path.delete(0, "end")
            self.entry_path.insert(0, folder)
            self.entry_path.configure(state="disabled")
            logging.info(f"Selected folder: {folder}")

    def run_actual_analysis(self):
        logging.info("Compiling instructions...")
        
        selected_folder = self.entry_path.get()
        if not selected_folder or selected_folder == "No folder selected...":
            logging.warning("You must select a folder first (Browse...)")
            return
            
        dir_path = Path(selected_folder)
        file_npz = list(dir_path.glob("*.npz"))
        file_pkl = list(dir_path.glob("*.pkl"))
        
        if not file_npz or not file_pkl:
            logging.error(f"[FATAL ERROR] Dataset or models are missing from the folder: {dir_path}")
            return

        if self.check_behavioral.get():
            file_mat = list(dir_path.glob("*.mat"))
            if not file_mat:
                logging.error(f"[FATAL ERROR] Behavioral Suite enabled, but no .mat files found in: {dir_path}")
                return
            
        name_dataset = file_npz[0].name
        
        if len(file_npz) > 1:
            logging.warning(f"Found {len(file_npz)} different datasets in the folder!")
            logging.warning(f"Automatically selected: {name_dataset}")
            logging.warning("If this is incorrect, clean the folder and try again.")

        regex_uniform = re.compile(r'(?i)(uniform|uniforme|unif|uni)')
        regex_zipfian = re.compile(r'(?i)(zipfian|zipfiana|zipf|zip)')

        uniform_path = None
        zipfian_path = None

        for pkl in file_pkl:
            name_file = pkl.name 
            
            if regex_uniform.search(name_file):
                if uniform_path:
                     logging.warning(f"Found multiple Uniform models! Automatically selecting the last one: {name_file}")
                uniform_path = str(pkl)
            elif regex_zipfian.search(name_file):
                if zipfian_path:
                    logging.warning(f"Found multiple Zipfian models! Automatically selecting the last one: {name_file}")
                zipfian_path = str(pkl)

        if not uniform_path or not zipfian_path:
            msg_error = "[FATAL ERROR] Failed to start analysis. Missing models or unrecognized names:\n"
            if not uniform_path:
                msg_error += " -> Uniform Model MISSING.\n"
            if not zipfian_path:
                msg_error += " -> Zipfian Model MISSING.\n"
            
            logging.error(msg_error)
            logging.error("Make sure the .pkl files contain 'uniform' and 'zipfian' in their names.")
            return

        logging.info(f"Found Dataset: {name_dataset}")
        logging.info(f"Uniform Model configured: {Path(uniform_path).name}")
        logging.info(f"Zipfian Model configured: {Path(zipfian_path).name}")

        seed_str = self.entry_seed.get().strip()
        if not seed_str:
            seed_val = 42
        else:
            try:
                seed_val = int(seed_str)
            except ValueError:
                logging.warning(f"Invalid seed input: '{seed_str}'. Defaulting to 42.")
                seed_val = 42
        
        global_layer = self.menu_layers.get()
        arch_name = self.entry_architecture.get()
        if not arch_name:
            arch_name = "Unknown_Model"

        bins_str = self.entry_bins.get().strip()
        if not bins_str:
            bins_val = 5
        else:
            try:
                bins_val = int(bins_str)
            except ValueError:
                logging.warning(f"Invalid bins input: '{bins_str}'. Defaulting to 5.")
                bins_val = 5
                
        metric_val = self.menu_metric.get()
        probing_layer = self.menu_probing_layer.get()

        output_folder = RESULTS_DIR / f"analysis_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
        output_folder.mkdir(parents=True, exist_ok=True)
        
        config_data = {
            "seed": seed_val,
            "use_wandb": bool(self.check_wandb.get()),
            "output_root": output_folder.as_posix(),
            "layers": global_layer,
            "probing": {"enabled": bool(self.check_probing.get()), "layers": [probing_layer], "n_bins": bins_val},
            "rsa": {"enabled": bool(self.check_rsa.get()), "metric": metric_val},
            "powerlaw": {"enabled": bool(self.check_powerlaw.get())},
            "pca_geometry": {"enabled": bool(self.check_geometric.get())},
            "behavioral": {"enabled": bool(self.check_behavioral.get())},
            "models": [
                {
                    "arch": arch_name,
                    "distribution": "uniform",
                    "dataset_path": dir_path.as_posix(), 
                    "dataset_name": name_dataset, 
                    "model_uniform": Path(uniform_path).as_posix(),
                    "model_zipfian": Path(zipfian_path).as_posix()
                },
                {
                    "arch": arch_name,
                    "distribution": "zipfian",
                    "dataset_path": dir_path.as_posix(), 
                    "dataset_name": name_dataset, 
                    "model_uniform": Path(uniform_path).as_posix(),
                    "model_zipfian": Path(zipfian_path).as_posix()
                }
            ]
        }

        # Saving configs inside the results folder to keep root clean
        config_file = output_folder / "analysis_config.yaml"
        try:
            with open(config_file, "w", encoding="utf-8") as f:
                yaml.dump(config_data, f, default_flow_style=False, sort_keys=False)
            logging.info(f"[OK] File '{config_file.name}' generated.")
        except Exception as e:
            logging.error(f"[FATAL ERROR] Could not write YAML file: {e}")
            return
        
        self.start_btn.configure(state="disabled", text="Analysis in progress... (Check the terminal)")
        self.btn_demo.configure(state="disabled")
        
        thread = threading.Thread(
            target=self._run_worker, 
            args=(config_file, output_folder, "Actual Analysis", self.start_btn, "START ANALYSIS"),
            daemon=True
        )
        thread.start()

if __name__ == "__main__":
    app = GroundeepGUI()
    app.mainloop()