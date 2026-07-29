import numpy as np
import pandas as pd
import cantera as ct
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import os

class HotSpotAutoIgnitionModel:
    def __init__(self, mech_file, phi, rpm, start_ca_deg, fuel_dict, 
                 egr_frac=0.0, egr_comp=None, lube_ppm=0.0, lube_species=None):
        self.mech_file = mech_file
        self.rpm = rpm
        self.start_ca_deg = start_ca_deg
        self.deg_per_sec = self.rpm / 60.0 * 360.0
        
        print(f"Loading mechanism: {mech_file} ...")
        self.gas = ct.Solution(mech_file)
        
        # --- 1. 新気（燃料＋空気）の設定 ---
        total_fuel = sum(fuel_dict.values())
        fuel_str = ", ".join([f"{k}:{v/total_fuel}" for k, v in fuel_dict.items()])
        self.gas.set_equivalence_ratio(phi, fuel_str, 'O2:1.0, N2:3.76')
        Y_fresh = self.gas.Y
        
        # --- 2. 内部EGRの混合（質量分率ベース） ---
        if egr_frac > 0.0 and egr_comp is not None:
            egr_str = ", ".join([f"{k}:{v}" for k, v in egr_comp.items()])
            self.gas.X = egr_str
            Y_egr = self.gas.Y
            self.gas.Y = (1.0 - egr_frac) * Y_fresh + egr_frac * Y_egr
            print(f"  -> Blended internal EGR (Mass Fraction: {egr_frac*100:.1f}%)")
        else:
            self.gas.Y = Y_fresh
            
        # --- 3. 油蒸気（Lube Oil）の添加（モルppmベース） ---
        if lube_species is not None and lube_ppm > 0.0:
            if lube_species in self.gas.species_names:
                X_current = self.gas.X
                sp_idx = self.gas.species_index(lube_species)
                X_current[sp_idx] += lube_ppm * 1e-6
                self.gas.X = X_current # Canteraが自動でモル分率を1.0に再規格化します
                print(f"  -> Added Lube Oil: {lube_ppm} ppm of {lube_species}")
            else:
                print(f"  -> Warning: Lube species '{lube_species}' not found in mechanism. Skipping.")

        # フレッシュな混合気組成を保存
        self.initial_X = self.gas.X 
        
        # トレース用変数
        self.time_trace = None
        self.ca_trace = None
        self.P_target_trace = None
        self.T_cfd_trace = None
        self.P_target_func = None
        self.T_cfd_func = None
        self.base_T_start = None
        self.base_P_start = None

    def load_or_generate_pressure(self, filepath):
        """CFDデータが存在すれば読み込み、なければダミーデータを生成して初期値をセットする"""
        if os.path.exists(filepath):
            print(f"Loading external data from {filepath} ...")
            df = pd.read_csv(filepath)
            df = df.dropna(subset=['CA_deg', 'Pressure_MPa', 'Temp_K'])
            self.ca_trace = df['CA_deg'].values
            self.P_target_trace = df['Pressure_MPa'].values * 1e6
            self.T_cfd_trace = df['Temp_K'].values
            self.time_trace = (self.ca_trace - self.ca_trace[0]) / self.deg_per_sec
        else:
            print(f"Target file not found. Generating dummy pressure trace...")
            end_ca_deg = 60.0
            num_points = 1000
            self.ca_trace = np.linspace(-180.0, end_ca_deg, num_points)
            self.time_trace = (self.ca_trace - self.ca_trace[0]) / self.deg_per_sec
            
            p_init = 1.0e5
            p_peak = 6.0e6
            p_peak_ca = 0.0
            width_ca = 40.0
            self.P_target_trace = p_init + (p_peak - p_init) * np.exp(-((self.ca_trace - p_peak_ca) / width_ca)**2)
            
            gamma = 1.35
            T_init = 350.0
            self.T_cfd_trace = T_init * (self.P_target_trace / p_init)**((gamma - 1.0) / gamma)

        self.P_target_func = interp1d(self.time_trace, self.P_target_trace, kind='cubic', fill_value="extrapolate")
        self.T_cfd_func = interp1d(self.time_trace, self.T_cfd_trace, kind='cubic', fill_value="extrapolate")
        
        start_time = (self.start_ca_deg - self.ca_trace[0]) / self.deg_per_sec
        self.base_P_start = float(self.P_target_func(start_time))
        self.base_T_start = float(self.T_cfd_func(start_time))
        
        print(f"Calculation starts at CA = {self.start_ca_deg} deg")
        print(f"  -> Base Initial Pressure: {self.base_P_start / 1e5:.2f} bar")
        print(f"  -> Base Initial Temperature: {self.base_T_start:.2f} K")

    def run_simulation(self, T_offset, track_species=None):
        """閉鎖系の体積強制駆動（厳密等エントロピーV(t)）シミュレーションを実行"""
        print(f"Running Case: T_offset = +{T_offset} K ...")
        
        self.gas.X = self.initial_X
        start_T = self.base_T_start + T_offset
        self.gas.TP = start_T, self.base_P_start
        
        # 記録用化学種のインデックス取得
        valid_species = []
        sp_indices = []
        if track_species:
            for sp in track_species:
                if sp in self.gas.species_names:
                    valid_species.append(sp)
                    sp_indices.append(self.gas.species_index(sp))
                else:
                    print(f"  -> Warning: Species '{sp}' not found for tracking.")

        reactor = ct.IdealGasReactor(self.gas, clone=False)
        V_0 = 1.0 
        reactor.volume = V_0 
        
        # --- 厳密な等エントロピー体積履歴 V(t) の事前計算 ---
        start_time = (self.start_ca_deg - self.ca_trace[0]) / self.deg_per_sec
        end_time = self.time_trace[-1]
        
        time_array = np.linspace(start_time, end_time, 2000)
        sim_time_array = time_array - start_time 
        P_target_array = self.P_target_func(time_array)
        
        V_array = np.zeros_like(time_array)
        self.gas.TP = start_T, self.base_P_start
        s0 = self.gas.entropy_mass
        v0 = self.gas.volume_mass
        
        for i, p_target in enumerate(P_target_array):
            self.gas.SP = s0, p_target
            V_array[i] = self.gas.volume_mass / v0
            
        self.gas.TP = start_T, self.base_P_start # リセット
        dVdt_array = np.gradient(V_array, time_array)
        
        env_gas = ct.Solution('air.yaml')
        env = ct.Reservoir(env_gas, clone=False)
        
        wall = ct.Wall(reactor, env)
        wall.area = 1.0
        wall.velocity = ct.Tabulated1(sim_time_array, dVdt_array)
        
        net = ct.ReactorNet([reactor])
        
        # 記録用リスト
        res_time, res_ca, res_T, res_P = [], [], [], []
        res_X = []
        
        sim_time = 0.0
        max_sim_time = end_time - start_time
        dt_record = (0.2) / self.deg_per_sec 
        ignition_ca = None
        
        while sim_time < max_sim_time:
            sim_time += dt_record
            if sim_time > max_sim_time:
                sim_time = max_sim_time
                
            try:
                net.advance(sim_time)
            except ct.CanteraError as e:
                current_ca = self.start_ca_deg + sim_time * self.deg_per_sec
                print(f"  => Auto-Ignition stiffness limit reached at CA = {current_ca:.1f} deg.")
                break
                
            current_ca = self.start_ca_deg + sim_time * self.deg_per_sec
            
            res_time.append(sim_time)
            res_ca.append(current_ca)
            res_T.append(reactor.T)
            res_P.append(reactor.thermo.P)
            
            if valid_species:
                res_X.append(reactor.thermo.X[sp_indices])
            
            # 着火判定
            if ignition_ca is None and len(res_T) > 2:
                dT_dt = (res_T[-1] - res_T[-2]) / dt_record
                if dT_dt > 5e6:
                    ignition_ca = current_ca
                    print(f"  => Ignition detected at CA = {ignition_ca:.2f} deg")

        return np.array(res_time), np.array(res_ca), np.array(res_T), np.array(res_P), np.array(res_X), valid_species, ignition_ca

# ==========================================
# 実行ブロック
# ==========================================
if __name__ == "__main__":
    MECH_FILE = 'gri30.yaml'
    FUEL_DICT = {'CH4': 90, 'C2H6': 6, 'C3H8': 4}
    PHI = 1
    RPM = 1
    START_CA_DEG = -3
    
    # 追加機能パラメータ
    EGR_FRAC = 0.
    EGR_COMP = {'CO2': 0.08, 'H2O': 0.08, 'N2': 0.74, 'O2': 0.10}
    LUBE_PPM = 0.0 # 50 ppm
    LUBE_SPECIES = 'CH4' # GRIメカニズムに油蒸気種がない場合はCH4等で代替テスト可能
    
    T_OFFSETS = [0,20,40,60,80,100,120,140]
    TRACK_SPECIES = ['OH', 'H2O2', 'CO', 'CH4'] # CSVに出力したい化学種
    
    model = HotSpotAutoIgnitionModel(
        mech_file=MECH_FILE, phi=PHI, rpm=RPM, start_ca_deg=START_CA_DEG, fuel_dict=FUEL_DICT,
        egr_frac=EGR_FRAC, egr_comp=EGR_COMP, lube_ppm=LUBE_PPM, lube_species=LUBE_SPECIES
    )
    
    model.load_or_generate_pressure(filepath='cfd_results_real.csv')
    
    results = {}
    for offset in T_OFFSETS:
        t_sec, ca, T, P, X_arr, valid_sp, ign_ca = model.run_simulation(T_offset=offset, track_species=TRACK_SPECIES)
        results[offset] = {'ca': ca, 'T': T, 'P': P, 'ign_ca': ign_ca}
        
        # --- CSVファイルの出力 ---
        df_out = pd.DataFrame({
            'Time_s': t_sec,
            'CA_deg': ca,
            'Pressure_Pa': P,
            'Temperature_K': T
        })
        for i, sp in enumerate(valid_sp):
            df_out[f'X_{sp}'] = X_arr[:, i]
            
        csv_filename = f'results_offset_{offset}K.csv'
        df_out.to_csv(csv_filename, index=False)
        print(f"  -> Saved {csv_filename}")
        
    # --- グラフの描画とPNG保存 ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    target_ca_plot = np.linspace(START_CA_DEG, 60.0, 500)
    target_time_plot = (target_ca_plot - model.ca_trace[0]) / model.deg_per_sec
    target_P_plot = model.P_target_func(target_time_plot)
    target_T_plot = model.T_cfd_func(target_time_plot)
    
    ax1.plot(target_ca_plot, target_P_plot / 1e6, 'k--', linewidth=2, label='Target P (CFD / Dummy)')
    ax2.plot(target_ca_plot, target_T_plot, 'k--', linewidth=2, label='Target T (CFD / Dummy)')
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(T_OFFSETS)))
    for idx, offset in enumerate(T_OFFSETS):
        c = colors[idx]
        res = results[offset]
        label_ign = f" (Ign: {res['ign_ca']:.1f} deg)" if res['ign_ca'] else ""
        
        ax1.plot(res['ca'], res['P'] / 1e6, color=c, label=f'+{offset}K{label_ign}')
        ax2.plot(res['ca'], res['T'], color=c, label=f'+{offset}K')
        
    ax1.set_ylabel('Pressure [MPa]')
    ax1.legend(loc='upper right')
    ax1.grid(True)
    
    ax2.set_xlabel('Crank Angle [deg ATDC]')
    ax2.set_ylabel('Temperature [K]')
    ax2.set_xlim([START_CA_DEG, 50])
    ax2.legend(loc='upper left')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('ignition_results.png', dpi=300)
    print("\nSaved plot image to ignition_results.png")
    
    plt.show()