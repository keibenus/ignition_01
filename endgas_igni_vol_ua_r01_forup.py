import numpy as np
import pandas as pd
import cantera as ct
import matplotlib.pyplot as plt
import os

class EndGasAutoIgnitionModel:
    def __init__(self, mech_file, initial_T, initial_P, fuel_dict, phi, rpm, start_ca_deg, egr_mass_fraction=0.0, egr_comp=None, lube_ppm=0.0, lube_species=None):
        self.mech_file = mech_file
        self.rpm = rpm
        self.start_ca_deg = start_ca_deg
        self.deg_per_sec = self.rpm / 60.0 * 360.0
        
        print(f"Loading mechanism: {mech_file} ...")
        self.gas = ct.Solution(mech_file)
        
        total_fuel = sum(fuel_dict.values())
        fuel_str = ", ".join([f"{k}:{v/total_fuel}" for k, v in fuel_dict.items()])
        self.gas.set_equivalence_ratio(phi, fuel_str, 'O2:1.0, N2:3.76')
        
        if egr_mass_fraction > 0.0 and egr_comp is not None:
            Y_fresh = self.gas.Y
            comp_dict = egr_comp.copy()
            if 'Air' in comp_dict:
                air_val = comp_dict.pop('Air')
                comp_dict['O2'] = comp_dict.get('O2', 0.0) + air_val * 0.21
                comp_dict['N2'] = comp_dict.get('N2', 0.0) + air_val * 0.79
            
            egr_str = ", ".join([f"{k}:{v}" for k, v in comp_dict.items()])
            self.gas.X = egr_str
            Y_egr = self.gas.Y
            self.gas.Y = (1.0 - egr_mass_fraction) * Y_fresh + egr_mass_fraction * Y_egr
            
        if lube_species is not None and lube_ppm > 0.0:
            if lube_species in self.gas.species_names:
                X_current = self.gas.X
                X_current[self.gas.species_index(lube_species)] += lube_ppm * 1e-6
                self.gas.X = X_current
                print(f"  -> Added trace species: {lube_ppm} ppm of {lube_species}")
            else:
                print(f"  -> Warning: Lube species '{lube_species}' not found in mechanism. Skipping.")

        self.gas.TP = initial_T, initial_P
        self.initial_T = initial_T
        self.initial_P = initial_P
        
        # ★追加: 初期化時のフレッシュな混合気組成を記憶しておく★
        self.initial_X = self.gas.X 
        
        self.time = None
        self.ca_trace = None
        self.P_trace = None
        self.ahrr_trace = None
        self.xb_trace = None
        self.T_cfd_trace = None
        self.T_u_trace = None 
        self.V_u_trace = None
        self.m_u_trace = None

    def load_csv_data(self, filepath):
        """外部データ読み込み"""
        print(f"Loading external data from {filepath} ...")
        df = pd.read_csv(filepath)
        df = df.dropna(subset=['CA_deg', 'Pressure_MPa', 'HRR_J_deg'])
        
        self.ca_trace = df['CA_deg'].values
        self.time = (self.ca_trace - self.start_ca_deg) / self.deg_per_sec
        self.P_trace = df['Pressure_MPa'].values * 1e6
        
        if np.any(self.P_trace <= 0):
            self.P_trace = np.clip(self.P_trace, 1.0, None)
            
        if 'Temp_K' in df.columns:
            self.T_cfd_trace = df['Temp_K'].values
        else:
            self.T_cfd_trace = np.zeros_like(self.ca_trace)
        
        self.ahrr_trace = df['HRR_J_deg'].values
        d_ca = np.gradient(self.ca_trace)
        cumulative_heat = np.cumsum(self.ahrr_trace * d_ca)
        max_heat = cumulative_heat[-1]
        self.xb_trace = cumulative_heat / max_heat if max_heat > 0 else np.zeros_like(cumulative_heat)
        self.xb_trace = np.clip(self.xb_trace, 0.0, 1.0)
        print("Data loaded successfully.")

    def generate_dummy_data(self, dummy_filename, end_ca_deg=60.0, num_points=500, p_init=3.0e5, p_peak=1.2e7, 
                            p_peak_ca=10.0, ahrr_peak_ca=10.0, ahrr_width_ca=15.0):
        """ダミーデータの生成とCSV出力"""
        print(f"Generating dummy data and saving to {dummy_filename} ...")
        self.ca_trace = np.linspace(self.start_ca_deg, end_ca_deg, num_points)
        self.time = (self.ca_trace - self.start_ca_deg) / self.deg_per_sec
        
        t_p_peak = (p_peak_ca - self.start_ca_deg) / self.deg_per_sec
        p_width_s = 0.003
        self.P_trace = p_init + (p_peak - p_init) * np.exp(-((self.time - t_p_peak) / p_width_s)**2)
        
        Q_total_dummy = 1500.0 
        ahrr_raw = np.exp(-0.5 * ((self.ca_trace - ahrr_peak_ca) / ahrr_width_ca)**2)
        d_ca = np.gradient(self.ca_trace)
        self.ahrr_trace = ahrr_raw / np.sum(ahrr_raw * d_ca) * Q_total_dummy
        
        cumulative_heat = np.cumsum(self.ahrr_trace * d_ca)
        self.xb_trace = cumulative_heat / cumulative_heat[-1]
        
        gamma_dummy = 1.35
        self.T_cfd_trace = self.initial_T * (self.P_trace / p_init)**((gamma_dummy - 1.0) / gamma_dummy)
        
        df_dummy = pd.DataFrame({
            'CA_deg': self.ca_trace, 'Pressure_MPa': self.P_trace / 1e6,
            'HRR_J_deg': self.ahrr_trace, 'Temp_K': self.T_cfd_trace
        })
        df_dummy.to_csv(dummy_filename, index=False)
        print("Dummy data generation completed.")

    def precalculate_unburned_state(self, alpha=1.0, m_total=1e-3, T_offset=0.0):
        """Phase 1 & 2: 目標体積と理論温度の事前計算"""
        # ★追加: 事前計算の前にもガス組成を新気にリセット★
        self.gas.X = self.initial_X 
        
        xb_safe = np.clip(self.xb_trace, 0.0, 0.999) 
        self.m_u_trace = m_total * (1.0 - xb_safe)
        
        self.T_u_trace = np.zeros_like(self.time)
        self.V_u_trace = np.zeros_like(self.time)
        
        start_T = self.initial_T + T_offset
        self.gas.TP = start_T, self.P_trace[0]
        self.T_u_trace[0] = start_T
        self.V_u_trace[0] = self.m_u_trace[0] / self.gas.density
        
        for i in range(1, len(self.time)):
            self.gas.TP = self.T_u_trace[i-1], self.P_trace[i]
            gamma = self.gas.cp_mass / self.gas.cv_mass
            p_ratio = self.P_trace[i] / self.P_trace[i-1]
            exponent = alpha * (gamma - 1.0) / gamma
            self.T_u_trace[i] = self.T_u_trace[i-1] * (p_ratio ** exponent)
            
            self.gas.TP = self.T_u_trace[i], self.P_trace[i]
            self.V_u_trace[i] = self.m_u_trace[i] / self.gas.density
            
        return self.T_u_trace.copy(), self.V_u_trace.copy()

    def evaluate_ignition_volume_with_heatloss(self, T_offset=0.0, heat_transfer_coeff=0.0, wall_temp=450.0, track_species=None):
        """Phase 3: 体積駆動 ＋ 熱伝達(UA) ハイブリッドモデル"""
        print(f"Starting Volume-Driven Reactive Simulation (Offset: +{T_offset}K, U: {heat_transfer_coeff})...")
        
        # ★追加: 反応計算のスタート時に、ガス組成を確実にフレッシュな新気にリセット★
        self.gas.X = self.initial_X 
        
        start_T = self.initial_T + T_offset
        self.gas.TP = start_T, self.P_trace[0]
        
        species_indices = []
        valid_species = []
        if track_species:
            for sp in track_species:
                if sp in self.gas.species_names:
                    species_indices.append(self.gas.species_index(sp))
                    valid_species.append(sp)
                else:
                    print(f"  -> Warning: Species '{sp}' not found for tracking. Skipping.")
        
        reactor = ct.IdealGasReactor(self.gas, clone=False)
        reactor.volume = self.V_u_trace[0]
        
        env_mech_gas = ct.Solution('air.yaml')
        env_mech = ct.Reservoir(env_mech_gas, clone=False)
        wall_mech = ct.Wall(reactor, env_mech)
        wall_mech.area = 1.0
        dV_dt = np.gradient(self.V_u_trace, self.time)
        wall_mech.velocity = ct.Tabulated1(self.time, dV_dt)
        
        env_thermal_gas = ct.Solution('air.yaml')
        env_thermal_gas.TP = wall_temp, self.P_trace[0]
        env_thermal = ct.Reservoir(env_thermal_gas, clone=False)
        wall_thermal = ct.Wall(reactor, env_thermal)
        sphere_area = (np.pi)**(1/3) * (6 * self.V_u_trace[0])**(2/3)
        wall_thermal.area = sphere_area
        wall_thermal.heat_transfer_coeff = heat_transfer_coeff
        
        exhaust_gas = ct.Solution('air.yaml')
        exhaust = ct.Reservoir(exhaust_gas, clone=False)
        dm_dt = np.gradient(self.m_u_trace, self.time)
        mdot_out = np.clip(-dm_dt, 0.0, None)
        mfc = ct.MassFlowController(reactor, exhaust)
        
        net = ct.ReactorNet([reactor])
        
        T_res = np.zeros_like(self.time)
        P_res = np.zeros_like(self.time)
        X_res = np.zeros((len(self.time), len(valid_species)))
        
        T_res[0] = self.gas.T
        P_res[0] = self.gas.P
        if valid_species:
            X_res[0, :] = self.gas.X[species_indices]
        
        ignition_detected = False
        ign_idx = None
        ign_ca = -600.0 
        
        initial_mass = self.m_u_trace[0] 
        
        for i in range(1, len(self.time)):
            mfc.mass_flow_coeff = mdot_out[i-1]
            
            if initial_mass > 0:
                mass_ratio = self.m_u_trace[i] / initial_mass
                wall_thermal.heat_transfer_coeff = heat_transfer_coeff * mass_ratio
            
            try:
                net.advance(self.time[i])
            except ct.CanteraError:
                print(f"  => Auto-Ignition triggered intense stiffness at CA={self.ca_trace[i]:.1f} deg.")
                T_res[i:] = np.nan
                P_res[i:] = np.nan
                X_res[i:, :] = np.nan
                break
                
            T_res[i] = self.gas.T
            P_res[i] = self.gas.P
            if valid_species:
                X_res[i, :] = self.gas.X[species_indices]
            
            if not ignition_detected:
                dT_dt = (T_res[i] - T_res[i-1]) / (self.time[i] - self.time[i-1])
                if dT_dt > 1e7:
                    ignition_detected = True
                    ign_idx = i
                    ign_ca = self.ca_trace[i]
                    print(f"  => Auto-ignition at CA = {ign_ca:.1f} deg (dT/dt: {dT_dt:.1e} K/s)")
        
        print("Simulation completed.\n")
        return T_res, P_res, X_res, valid_species, ign_ca


# ==========================================
# 実行ブロック
# ==========================================
if __name__ == "__main__":
    
    MECH_FILE = 'gri30.yaml'
    INITIAL_T = 0.0
    INITIAL_P = 0.0e6
    FUEL_DICT = {'CH4': 90, 'C2H6': 6, 'C3H8': 4}
    PHI = 1.0 / 1.0
    LAMBDA_VAL = 1.0 / PHI 
    
    RPM = 0.0
    START_CA_DEG = 0.0
    EGR_FRAC = 0.0
    EGR_COMP = {'N2O': 0.0002, 'CO2': 0.10, 'H2O': 0.10, 'Air': 0.7998}
    LUBE_PPM = 0.0
    LUBE_SPECIES = 'NC7H16'
    
    # ユーザー入力によるオフセット温度の配列
    T_OFFSETS = [0.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0]  
    TRACK_SPECIES = ['CH4', 'O2', 'OH', 'CH2O', 'H2O2', 'CO'] 
    
    HEAT_TRANSFER_U = 0.0 
    WALL_TEMP = 0.0 
    
    TARGET_CSV_FILE = 'cfd_results_real.csv'   
    DUMMY_CSV_FILE  = 'cfd_results_dummy.csv'  
    
    model = EndGasAutoIgnitionModel(
        mech_file=MECH_FILE, initial_T=INITIAL_T, initial_P=INITIAL_P, 
        fuel_dict=FUEL_DICT, phi=PHI, rpm=RPM, start_ca_deg=START_CA_DEG,
        egr_mass_fraction=EGR_FRAC, egr_comp=EGR_COMP, lube_ppm=LUBE_PPM, lube_species=LUBE_SPECIES
    )
    
    if os.path.exists(TARGET_CSV_FILE):
        model.load_csv_data(filepath=TARGET_CSV_FILE)
    else:
        print(f"\n--- Target file '{TARGET_CSV_FILE}' not found. Fallback to dummy data. ---")
        model.generate_dummy_data(
            dummy_filename=DUMMY_CSV_FILE, end_ca_deg=60.0, 
            p_peak=1.2e7, p_peak_ca=12.0, ahrr_peak_ca=8.0, ahrr_width_ca=15.0
        )
    
    results_dict = {} 
    summary_results = [] 
    
    for offset in T_OFFSETS:
        print(f"--- Running Case: T_offset = +{offset}K ---")
        
        T_u_theo, V_u_theo = model.precalculate_unburned_state(T_offset=offset)
        
        T_res, P_res, X_res, valid_sp, ign_ca = model.evaluate_ignition_volume_with_heatloss(
            T_offset=offset, heat_transfer_coeff=HEAT_TRANSFER_U, wall_temp=WALL_TEMP, track_species=TRACK_SPECIES
        )
        
        summary_results.append({
            'T_offset_K': offset,
            'Excess_Air_Ratio_Lambda': LAMBDA_VAL,
            'Ignition_CA_deg': ign_ca
        })
        
        results_dict[offset] = {
            'T_u_theo': T_u_theo,
            'T_res': T_res,
            'P_res': P_res
        }
        
        df_out = pd.DataFrame({
            'Time_s': model.time,
            'CA_deg': model.ca_trace,
            'Theory_Tu_K': T_u_theo,
            'Reactor_Temp_K': T_res,
            'Reactor_Pressure_Pa': P_res
        })
        
        for idx, sp in enumerate(valid_sp):
            df_out[f'X_{sp}'] = X_res[:, idx]
            
        csv_filename = f'ignition_results_offset_{offset}K.csv'
        df_out.to_csv(csv_filename, index=False)
        print(f"Saved time-history results to {csv_filename}\n")

    df_summary = pd.DataFrame(summary_results)
    summary_filename = 'ignition_summary.csv'
    df_summary.to_csv(summary_filename, index=False)
    print(f"Saved auto-ignition summary to {summary_filename}\n")

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(T_OFFSETS)))
    
    ax1.plot(model.ca_trace, model.T_cfd_trace, 'g-', linewidth=2, label='CFD Temp (Reference)')
    for idx, offset in enumerate(T_OFFSETS):
        c = colors[idx]
        # ax1.plot(model.ca_trace, results_dict[offset]['T_u_theo'], color=c, linestyle='--', linewidth=1.0, alpha=0.7)
        ax1.plot(model.ca_trace, results_dict[offset]['T_res'], color=c, linestyle='-', linewidth=1.5, label=f'Reactor Temp (+{offset}K)')
        
    ax1.set_ylabel('Temperature [K]')
    ax1.set_title('0D End-Gas Auto-Ignition Simulation (Volume-Driven + Heat Loss)')
    ax1.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0.)
    ax1.grid(True)
    
    ax2.plot(model.ca_trace, model.P_trace / 1e5, 'k--', linewidth=2, label='Input CFD Pressure')
    for idx, offset in enumerate(T_OFFSETS):
        c = colors[idx]
        ax2.plot(model.ca_trace, results_dict[offset]['P_res'] / 1e5, color=c, linestyle='-', linewidth=1.5, label=f'Reactor Pressure (+{offset}K)')
        
    ax2.set_ylabel('Pressure [bar]')
    ax2.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0.)
    ax2.grid(True)
    
    ax3.plot(model.ca_trace, model.ahrr_trace, 'm-', linewidth=2, label='Input HRR [J/deg]')
    ax3.fill_between(model.ca_trace, model.ahrr_trace, color='magenta', alpha=0.1)
    ax3.set_xlabel('Crank Angle [deg ATDC]')
    ax3.set_ylabel('Apparent HRR [J/deg]')
    ax3.set_xlim([-20, 50])
    ax3.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0.)
    ax3.grid(True)
    
    plt.tight_layout()
    img_filename = 'ignition_analysis_results.png'
    plt.savefig(img_filename, dpi=300, bbox_inches='tight')
    print(f"Saved plot image to {img_filename}")
    
    plt.show()