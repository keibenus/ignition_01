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
        
        # 解析用変数の初期化
        self.time = None
        self.ca_trace = None
        self.P_trace = None
        self.ahrr_trace = None
        self.xb_trace = None
        self.T_cfd_trace = None # CFD温度比較用
        self.m_u_trace = None
        self.T_u_trace = None
        self.V_u_trace = None

    def load_csv_data(self, filepath):
        """
        指定されたCSVファイルからデータを読み込み、物理演算用の単位に変換する。
        想定列: CA_deg, Pressure_MPa, HRR_J_deg, Temp_K
        """
        print(f"Loading external data from {filepath} ...")
        df = pd.read_csv(filepath)
        
        # ==========================================
        # 追加: データクリーニング（安全対策）
        # ==========================================
        # 1. 必要な列に NaN (空白セルや末尾の空行) があれば、その行を削除
        df = df.dropna(subset=['CA_deg', 'Pressure_MPa', 'HRR_J_deg'])
        
        self.ca_trace = df['CA_deg'].values
        # クランク角から時間[s]への変換 (start_ca_degを基準とする)
        self.time = (self.ca_trace - self.start_ca_deg) / self.deg_per_sec
        
        # 圧力 [MPa] -> [Pa]
        self.P_trace = df['Pressure_MPa'].values * 1e6
        
        # 2. 圧力が0以下になっていないかのチェック (絶対圧指定の確認)
        if np.any(self.P_trace <= 0):
            print("  -> Warning: Pressure array contains zero or negative values.")
            print("  -> CFD data might be in gauge pressure. Clipping to a small positive value to avoid NaN errors.")
            self.P_trace = np.clip(self.P_trace, 1.0, None) # 0割りやNaN連鎖を防ぐ
        # ==========================================
        
        # 温度 [K] (比較用のみ。もしTemp_K列が欠損していても計算は回るようにgetで対応)
        if 'Temp_K' in df.columns:
            self.T_cfd_trace = df['Temp_K'].values
        else:
            self.T_cfd_trace = np.zeros_like(self.ca_trace)
        
        # 熱発生率 [J/deg] から 質量燃焼割合(MFB) を算出
        self.ahrr_trace = df['HRR_J_deg'].values
        d_ca = np.gradient(self.ca_trace)
        cumulative_heat = np.cumsum(self.ahrr_trace * d_ca)
        max_heat = cumulative_heat[-1]
        
        if max_heat > 0:
            self.xb_trace = cumulative_heat / max_heat
        else:
            self.xb_trace = np.zeros_like(cumulative_heat)
            
        # 安全対策 (0〜1の範囲に収める)
        self.xb_trace = np.clip(self.xb_trace, 0.0, 1.0)
        print("Data loaded successfully.")

    def generate_dummy_data(self, dummy_filename, end_ca_deg=60.0, num_points=500, p_init=3.0e5, p_peak=1.2e7, 
                            p_peak_ca=10.0, ahrr_peak_ca=10.0, ahrr_width_ca=15.0):
        """
        ダミーデータを生成し、CSVに出力した上で内部変数に格納する。
        """
        print(f"Generating dummy data and saving to {dummy_filename} ...")
        
        self.ca_trace = np.linspace(self.start_ca_deg, end_ca_deg, num_points)
        self.time = (self.ca_trace - self.start_ca_deg) / self.deg_per_sec
        
        # 1. 圧力波形の生成 (最終的にPaで保持)
        t_p_peak = (p_peak_ca - self.start_ca_deg) / self.deg_per_sec
        p_width_s = 0.003
        self.P_trace = p_init + (p_peak - p_init) * np.exp(-((self.time - t_p_peak) / p_width_s)**2)
        
        # 2. 熱発生率(HRR)の生成 [J/deg] (総発熱量を仮に1500Jとしてガウス分布をスケーリング)
        Q_total_dummy = 1500.0 
        ahrr_raw = np.exp(-0.5 * ((self.ca_trace - ahrr_peak_ca) / ahrr_width_ca)**2)
        d_ca = np.gradient(self.ca_trace)
        # 積分値がQ_total_dummyになるように規格化
        self.ahrr_trace = ahrr_raw / np.sum(ahrr_raw * d_ca) * Q_total_dummy
        
        # MFBの算出
        cumulative_heat = np.cumsum(self.ahrr_trace * d_ca)
        self.xb_trace = cumulative_heat / cumulative_heat[-1]
        
        # 3. CFD温度のダミー (純粋なポリトロープ圧縮として概算)
        gamma_dummy = 1.35
        self.T_cfd_trace = self.initial_T * (self.P_trace / p_init)**((gamma_dummy - 1.0) / gamma_dummy)
        
        # 4. 指定されたフォーマットでCSVに出力
        df_dummy = pd.DataFrame({
            'CA_deg': self.ca_trace,
            'Pressure_MPa': self.P_trace / 1e6, # MPaに変換して出力
            'HRR_J_deg': self.ahrr_trace,
            'Temp_K': self.T_cfd_trace
        })
        df_dummy.to_csv(dummy_filename, index=False)
        print("Dummy data generation completed.")

    def precalculate_unburned_state(self, alpha=1.0, m_total=0.001, T_offset=0.0):
        """Phase 1 & 2: 未燃ガス体積・温度の計算"""
        print(f"Pre-calculating unburned gas state (Offset: +{T_offset}K, Alpha: {alpha})...")
        xb_safe = np.clip(self.xb_trace, 0.0, 0.999) 
        self.m_u_trace = m_total * (1.0 - xb_safe)
        
        self.T_u_trace = np.zeros_like(self.time)
        self.V_u_trace = np.zeros_like(self.time)
        
        start_T = self.initial_T + T_offset
        self.gas.TP = start_T, self.initial_P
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

    def evaluate_ignition_by_volume(self, T_offset=0.0):
        """Phase 3: 容積変化と質量抽出によるリアクター駆動"""
        print(f"Starting reactive simulation (Offset: +{T_offset}K)...")
        start_T = self.initial_T + T_offset
        self.gas.TP = start_T, self.initial_P
        
        reactor = ct.IdealGasReactor(self.gas, clone=False)
        reactor.volume = self.V_u_trace[0]
        
        env_gas = ct.Solution('air.yaml')
        env = ct.Reservoir(env_gas, clone=False)
        exhaust_gas = ct.Solution('air.yaml')
        exhaust = ct.Reservoir(exhaust_gas, clone=False)
        
        dV_dt = np.gradient(self.V_u_trace, self.time)
        wall = ct.Wall(reactor, env)
        wall.area = 1.0
        wall.velocity = ct.Tabulated1(self.time, dV_dt)
        
        dm_dt = np.gradient(self.m_u_trace, self.time)
        mdot_out = np.clip(-dm_dt, 0.0, None)
        mfc = ct.MassFlowController(reactor, exhaust)
        
        net = ct.ReactorNet([reactor])
        
        T_res = np.zeros_like(self.time)
        P_res = np.zeros_like(self.time)
        T_res[0] = reactor.T
        P_res[0] = reactor.thermo.P
        
        ignition_detected = False
        ign_idx = None
        
        for i in range(1, len(self.time)):
            mfc.mass_flow_coeff = mdot_out[i-1]
            try:
                net.advance(self.time[i])
            except ct.CanteraError:
                print(f"  => Solver failed at step {i} (CA={self.ca_trace[i]:.1f} deg). Knock severe.")
                T_res[i:] = np.nan
                P_res[i:] = np.nan
                break
                
            T_res[i] = reactor.T
            P_res[i] = reactor.thermo.P
            
            if not ignition_detected:
                dT_dt = (T_res[i] - T_res[i-1]) / (self.time[i] - self.time[i-1])
                if dT_dt > 1e7:
                    ignition_detected = True
                    ign_idx = i
                    print(f"  => Auto-ignition at CA = {self.ca_trace[i]:.1f} deg (dT/dt: {dT_dt:.1e} K/s)")
        
        print("Simulation completed.\n")
        return T_res, P_res


# ==========================================
# 実行ブロック
# ==========================================
if __name__ == "__main__":
    
    # -----------------------------------
    # 1. 入力パラメータとファイル名の定義
    # -----------------------------------
    MECH_FILE = '.yaml'
    INITIAL_T = 0
    INITIAL_P = 0
    FUEL_DICT = {'CH4': 0, 'C2H6': 60, 'C3H8': 0}
    PHI = 1.0 / 1.0
    RPM = 0.0
    START_CA_DEG = -0.0
    EGR_FRAC = 0.0
    EGR_COMP = {'N2O': 0.0002, 'CO2': 0.10, 'H2O': 0.10, 'Air': 0.7998}
    LUBE_PPM = 0.0
    LUBE_SPECIES = 'NC7H16'
    
    ALPHA_HEAT_LOSS = 0.95
    HOTSPOT_OFFSET = 30.0
    
    # -----------------------------------
    # 2. ファイル読み込み / ダミー生成ロジック
    # -----------------------------------
    TARGET_CSV_FILE = 'cfd_results_real.csv'   # 読み込みたい本命のファイル名
    DUMMY_CSV_FILE  = 'cfd_results_dummy.csv'  # ダミーを生成する場合の出力先ファイル名
    
    model = EndGasAutoIgnitionModel(
        mech_file=MECH_FILE, initial_T=INITIAL_T, initial_P=INITIAL_P, 
        fuel_dict=FUEL_DICT, phi=PHI, rpm=RPM, start_ca_deg=START_CA_DEG,
        egr_mass_fraction=EGR_FRAC, egr_comp=EGR_COMP, lube_ppm=LUBE_PPM, lube_species=LUBE_SPECIES
    )
    
    # 本命ファイルが存在すれば読み込み、無ければダミーを生成して使う
    if os.path.exists(TARGET_CSV_FILE):
        model.load_csv_data(filepath=TARGET_CSV_FILE)
    else:
        print(f"\n--- Target file '{TARGET_CSV_FILE}' not found. Fallback to dummy data. ---")
        model.generate_dummy_data(
            dummy_filename=DUMMY_CSV_FILE,
            end_ca_deg=60.0, 
            p_peak=1.4e7, p_peak_ca=10.0, 
            ahrr_peak_ca=8.0, ahrr_width_ca=4.0
        )
    
    # -----------------------------------
    # 3. ケーススタディの実行
    # -----------------------------------
    model.precalculate_unburned_state(alpha=ALPHA_HEAT_LOSS, T_offset=0.0)
    T_base_pre = model.T_u_trace.copy()
    T_base, P_base = model.evaluate_ignition_by_volume(T_offset=0.0)
    
    model.precalculate_unburned_state(alpha=ALPHA_HEAT_LOSS, T_offset=HOTSPOT_OFFSET)
    T_hot_pre = model.T_u_trace.copy()
    T_hot, P_hot = model.evaluate_ignition_by_volume(T_offset=HOTSPOT_OFFSET)
    
    # -----------------------------------
    # 4. 結果の可視化
    # -----------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    
    # 上段: 温度履歴 (CFD温度も併記)
    ax1.plot(model.ca_trace, model.T_cfd_trace, 'g-', linewidth=2, label='CFD Temp (Reference)')
    ax1.plot(model.ca_trace, T_base_pre, 'k--', linewidth=1.5, label='Pre-calc Tu (Base)')
    ax1.plot(model.ca_trace, T_base, 'b-', linewidth=1.5, label='Reactor Temp (Base)')
    ax1.plot(model.ca_trace, T_hot_pre, 'gray', linestyle='--', linewidth=1.5, label=f'Pre-calc Tu (+{HOTSPOT_OFFSET}K)')
    ax1.plot(model.ca_trace, T_hot, 'r-', linewidth=1.5, label=f'Reactor Temp (+{HOTSPOT_OFFSET}K)')
    ax1.set_ylabel('Temperature [K]')
    ax1.set_title('0D End-Gas Auto-Ignition Simulation (2-Zone Model)')
    ax1.legend(loc='upper left')
    ax1.grid(True)
    
    # 中段: 圧力履歴
    ax2.plot(model.ca_trace, model.P_trace / 1e5, 'k--', linewidth=2, label='Input CFD Pressure')
    ax2.plot(model.ca_trace, P_base / 1e5, 'b-', linewidth=1.5, label='Reactor Pressure (Base)')
    ax2.plot(model.ca_trace, P_hot / 1e5, 'r-', linewidth=1.5, label=f'Reactor Pressure (+{HOTSPOT_OFFSET}K)')
    ax2.set_ylabel('Pressure [bar]')
    ax2.legend(loc='upper left')
    ax2.grid(True)
    
    # 下段: 熱発生率 (AHRR) 波形 [J/deg]
    ax3.plot(model.ca_trace, model.ahrr_trace, 'm-', linewidth=2, label='Input HRR [J/deg]')
    ax3.fill_between(model.ca_trace, model.ahrr_trace, color='magenta', alpha=0.1)
    ax3.set_xlabel('Crank Angle [deg ATDC]')
    ax3.set_ylabel('Apparent HRR [J/deg]')
    ax3.set_xlim([-20, 50])
    ax3.legend(loc='upper left')
    ax3.grid(True)
    
    plt.tight_layout()
    plt.show()