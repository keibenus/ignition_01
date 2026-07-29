import numpy as np
import pandas as pd
import cantera as ct
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import os

class HotSpotAutoIgnitionModel:
    def __init__(self, mech_file, phi, rpm, start_ca_deg, fuel_dict, 
                 egr_frac=0.0, egr_comp=None, lube_ppm=0.0, lube_species=None,
                 bore=0.086, stroke=0.086, conn_rod=0.140, cr=14.0, c_turb=1.0):
        
        self.mech_file = mech_file
        self.rpm = rpm
        self.start_ca_deg = start_ca_deg
        self.deg_per_sec = self.rpm / 60.0 * 360.0
        
        # エンジン幾何パラメータ
        self.bore = bore
        self.stroke = stroke
        self.conn_rod = conn_rod
        self.cr = cr
        self.c_turb = c_turb
        self.mean_piston_speed = 2.0 * self.stroke * (self.rpm / 60.0)
        
        print(f"Loading mechanism: {mech_file} ...")
        self.gas = ct.Solution(mech_file)
        
        # --- 1. 新気（燃料＋空気）の設定 ---
        total_fuel = sum(fuel_dict.values())
        fuel_str = ", ".join([f"{k}:{v/total_fuel}" for k, v in fuel_dict.items()])
        self.gas.set_equivalence_ratio(phi, fuel_str, 'O2:1.0, N2:3.76')
        Y_fresh = self.gas.Y
        
        # --- 2. 内部EGRの混合 ---
        if egr_frac > 0.0 and egr_comp is not None:
            egr_str = ", ".join([f"{k}:{v}" for k, v in egr_comp.items()])
            self.gas.X = egr_str
            Y_egr = self.gas.Y
            self.gas.Y = (1.0 - egr_frac) * Y_fresh + egr_frac * Y_egr
            print(f"  -> Blended internal EGR (Mass Fraction: {egr_frac*100:.1f}%)")
        else:
            self.gas.Y = Y_fresh
            
        # --- 3. 油蒸気（Lube Oil）の添加 ---
        if lube_species is not None and lube_ppm > 0.0:
            if lube_species in self.gas.species_names:
                X_current = self.gas.X
                sp_idx = self.gas.species_index(lube_species)
                X_current[sp_idx] += lube_ppm * 1e-6
                self.gas.X = X_current # 自動で再規格化されます
                print(f"  -> Added Lube Oil: {lube_ppm} ppm of {lube_species}")
            else:
                print(f"  -> Warning: Lube species '{lube_species}' not found.")

        self.initial_X = self.gas.X 
        
        self.time_trace = None
        self.ca_trace = None
        self.P_target_trace = None
        self.T_cfd_trace = None
        self.P_target_func = None
        self.T_cfd_func = None
        self.base_T_start = None
        self.base_P_start = None

    def calc_tau_mix(self, ca_deg):
        """クランク角から積分スケールベースの混合時間 tau_mix を計算"""
        theta = np.radians(ca_deg)
        R = self.stroke / 2.0
        L = self.conn_rod
        
        # ピストンのTDCからの距離（リスト・キネマティクス）
        s_theta = R * np.cos(theta) + np.sqrt(L**2 - (R * np.sin(theta))**2)
        x_piston = (R + L) - s_theta
        
        # クリアランス高さ
        h_c = self.stroke / (self.cr - 1.0)
        h_theta = h_c + x_piston
        
        # 混合時間スケールの推算
        tau_mix = self.c_turb * (h_theta / self.mean_piston_speed)
        
        # 特異点（ゼロ割り）防止
        return max(tau_mix, 1e-6)

    def load_or_generate_pressure(self, filepath):
        if os.path.exists(filepath):
            print(f"Loading external data from {filepath} ...")
            df = pd.read_csv(filepath)
            df = df.dropna(subset=['CA_deg', 'Pressure_MPa', 'Temp_K'])
            self.ca_trace = df['CA_deg'].values
            self.P_target_trace = df['Pressure_MPa'].values * 1e6
            self.T_cfd_trace = df['Temp_K'].values
            self.time_trace = (self.ca_trace - self.ca_trace[0]) / self.deg_per_sec
        else:
            print(f"Target file not found. Generating dummy pressure & temperature trace...")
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

    def run_simulation(self, T_offset, track_species=None):
        print(f"Running Case: T_offset = +{T_offset} K ...")
        
        self.gas.X = self.initial_X
        start_T = self.base_T_start + T_offset
        self.gas.TP = start_T, self.base_P_start
        
        # メインリアクター（ホットスポット）
        reactor = ct.IdealGasReactor(self.gas, clone=False)
        reactor.volume = 1e-6 # 容積の絶対値は結果に影響しません
        
        # 圧力強制用のリザーバとフレキシブルウォール
        env_P_gas = ct.Solution('air.yaml')
        env_P_gas.TP = 300.0, self.base_P_start
        env_P_reactor = ct.IdealGasReactor(env_P_gas)
        env_P_reactor.volume = 1e10 # 巨大体積で圧力を固定
        
        wall_P = ct.Wall(reactor, env_P_reactor)
        wall_P.area = 1.0
        wall_P.expansion_rate_coeff = 1e-8 # 圧力差を即座に解消するゲイン
        
        # 乱流熱拡散用のバルクガスリザーバと熱伝達ウォール
        bulk_gas = ct.Solution('air.yaml')
        bulk_gas.TP = self.base_T_start, self.base_P_start
        bulk_reactor = ct.IdealGasReactor(bulk_gas)
        bulk_reactor.volume = 1e10 
        
        wall_heat = ct.Wall(reactor, bulk_reactor)
        wall_heat.area = 1.0
        
        # メインリアクターのみをネットワークに登録（境界リアクターは手動同期）
        net = ct.ReactorNet([reactor])
        
        # 出力用変数の準備
        valid_species = []
        sp_indices = []
        if track_species:
            for sp in track_species:
                if sp in self.gas.species_names:
                    valid_species.append(sp)
                    sp_indices.append(self.gas.species_index(sp))
                    
        res_time, res_ca, res_T, res_P, res_X = [], [], [], [], []
        
        sim_time = 0.0
        max_sim_time = self.time_trace[-1] - ((self.start_ca_deg - self.ca_trace[0]) / self.deg_per_sec)
        dt_step = 0.2 / self.deg_per_sec # 0.2 CA deg ごとのステップ
        ignition_ca = None
        
        while sim_time <= max_sim_time:
            current_ca = self.start_ca_deg + sim_time * self.deg_per_sec
            abs_time = sim_time + ((self.start_ca_deg - self.ca_trace[0]) / self.deg_per_sec)
            
            curr_P_target = float(self.P_target_func(abs_time))
            curr_T_bulk = float(self.T_cfd_func(abs_time))
            
            # 境界状態の動的更新
            env_P_gas.TP = 300.0, curr_P_target
            env_P_reactor.syncState()
            
            bulk_gas.TP = curr_T_bulk, curr_P_target
            bulk_reactor.syncState()
            
            # 動的乱流熱拡散の計算と更新
            tau_mix = self.calc_tau_mix(current_ca)
            mass = reactor.mass
            cv = reactor.thermo.cv_mass
            
            # U = (m * cv) / (tau_mix * A)
            U_val = (mass * cv) / (tau_mix * wall_heat.area)
            wall_heat.heat_transfer_coeff = U_val
            
            try:
                net.advance(sim_time)
            except ct.CanteraError:
                print(f"  => Auto-Ignition stiffness limit reached at CA = {current_ca:.1f} deg.")
                break
                
            res_time.append(sim_time)
            res_ca.append(current_ca)
            res_T.append(reactor.T)
            res_P.append(reactor.thermo.P)
            if valid_species:
                res_X.append(reactor.thermo.X[sp_indices])
            
            if ignition_ca is None and len(res_T) > 2:
                dT_dt = (res_T[-1] - res_T[-2]) / dt_step
                if dT_dt > 5e6:
                    ignition_ca = current_ca
                    print(f"  => Ignition detected at CA = {ignition_ca:.2f} deg")
                    
            sim_time += dt_step

        return np.array(res_time), np.array(res_ca), np.array(res_T), np.array(res_P), np.array(res_X), valid_species, ignition_ca

# ==========================================
# 実行ブロック
# ==========================================
if __name__ == "__main__":
    MECH_FILE = 'gri30.yaml'
    FUEL_DICT = {'CH4': 90, 'C2H6': 6, 'C3H8': 4}
    PHI = 0.
    RPM = 1
    START_CA_DEG = -
    
    # 幾何パラメータと混合モデルのチューニング定数
    BORE = 0.
    STROKE = 0.
    CONN_ROD = 0.
    CR = 1
    C_TURB =  # 混合の強さ（値が小さいほど速く混ざり、CFD温度に近づく）
    
    # 追加機能パラメータ
    EGR_FRAC = 0.0
    EGR_COMP = {'CO2': 0.08, 'H2O': 0.08, 'N2': 0.74, 'O2': 0.10}
    LUBE_PPM = 0.0 
    LUBE_SPECIES = 'CH4' 
    
    T_OFFSETS = [0,20,40,60,80,100,120,140,160]
    TRACK_SPECIES = ['OH', 'H2O2', 'CO', 'CH4'] 
    
    model = HotSpotAutoIgnitionModel(
        mech_file=MECH_FILE, phi=PHI, rpm=RPM, start_ca_deg=START_CA_DEG, fuel_dict=FUEL_DICT,
        egr_frac=EGR_FRAC, egr_comp=EGR_COMP, lube_ppm=LUBE_PPM, lube_species=LUBE_SPECIES,
        bore=BORE, stroke=STROKE, conn_rod=CONN_ROD, cr=CR, c_turb=C_TURB
    )
    
    model.load_or_generate_pressure(filepath='cfd_results_real.csv')
    
    results = {}
    for offset in T_OFFSETS:
        t_sec, ca, T, P, X_arr, valid_sp, ign_ca = model.run_simulation(T_offset=offset, track_species=TRACK_SPECIES)
        results[offset] = {'ca': ca, 'T': T, 'P': P, 'ign_ca': ign_ca}
        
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
        
    # --- グラフの描画 ---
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