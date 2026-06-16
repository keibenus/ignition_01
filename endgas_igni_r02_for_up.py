import numpy as np
import pandas as pd
from scipy.optimize import root_scalar
import cantera as ct
import matplotlib.pyplot as plt
import os

class EndGasAutoIgnitionModel:
    def __init__(self, mech_file, initial_T, initial_P, fuel_dict, phi, rpm, start_ca_deg, T_wall):
        """
        初期化と混合気組成の設定
        fuel_dict: 天然ガスの組成割合 (例: {'CH4': 0.9, 'C2H6': 0.06, 'C3H8': 0.04})
        phi: 当量比
        rpm: エンジン回転数
        start_ca_deg: 解析開始時のクランク角 [deg ATDC]
        """
        self.mech_file = mech_file
        self.T_wall = T_wall
        self.rpm = rpm
        self.start_ca_deg = start_ca_deg
        
        self.gas = ct.Solution(mech_file)
        
        # --- 変更箇所1: 燃料組成の正規化と当量比ベースの混合気作成 ---
        total_fuel = sum(fuel_dict.values())
        fuel_str = ", ".join([f"{k}:{v/total_fuel}" for k, v in fuel_dict.items()])
        self.gas.set_equivalence_ratio(phi, fuel_str, 'O2:1.0, N2:3.76')
        self.gas.TP = initial_T, initial_P
        
        self.initial_state = self.gas.state
        self.initial_T = initial_T
        self.initial_P = initial_P
        
        self.time = None
        self.ca_trace = None # クランク角の履歴 [deg]
        self.P_trace = None
        self.m_u_trace = None
        self.T_target_trace = None
        self.h_loss_trace = None

    def calc_crank_angle(self):
        """時間からクランク角を計算する内部関数"""
        if self.time is not None:
            self.ca_trace = self.start_ca_deg + self.time * (self.rpm / 60.0) * 360.0

    def load_csv_mode1_direct(self, filepath, col_time='Time_s', col_P='Pressure_Pa', col_mu='Mass_kg', col_Tu='Temp_K'):
        print(f"Loading direct CFD data from {filepath} ...")
        df = pd.read_csv(filepath)
        self.time = df[col_time].values
        self.P_trace = df[col_P].values
        self.m_u_trace = df[col_mu].values
        self.T_target_trace = df[col_Tu].values
        self.calc_crank_angle()
        print("Mode 1 data loaded successfully.")

    def _setup_reactor_network(self, disable_chemistry=False):
        if disable_chemistry:
            self.gas.set_multiplier(0.0)
        else:
            self.gas.set_multiplier(1.0)

        self.reactor = ct.IdealGasReactor(self.gas, clone=False)
        self.env_gas = ct.Solution('air.yaml')
        self.env = ct.Reservoir(self.env_gas, clone=False)
        
        self.wall = ct.Wall(self.reactor, self.env)
        self.wall.expansion_rate_coeff = 1e5
        self.wall.area = 1.0
        
        self.net = ct.ReactorNet([self.reactor])
        self.net.max_time_step = 1e-4 
        return self.reactor, self.env, self.wall, self.net

    def tune_heat_loss(self):
        print("Phase 1: Tuning heat loss (UA) to match target temperature...")
        self.gas.state = self.initial_state
        reactor, env, wall, net = self._setup_reactor_network(disable_chemistry=True)
        
        self.h_loss_trace = np.zeros_like(self.time)
        total_steps = len(self.time) - 1
        print_interval = max(1, total_steps // 10)
        
        for i in range(1, len(self.time)):
            if i % print_interval == 0 or i == total_steps:
                print(f"  Progress: {i}/{total_steps} steps ({(i/total_steps)*100:.0f}%)")

            target_T = self.T_target_trace[i]
            self.env_gas.TP = self.env_gas.T, self.P_trace[i]
            env.syncState()
            current_m_u = self.m_u_trace[i]
            
            if current_m_u < 1e-9:
                self.h_loss_trace[i] = self.h_loss_trace[i-1]
                continue
            
            state_backup = reactor.phase.state
            
            def residual(h_loss_guess):
                reactor.phase.state = state_backup
                net.initial_time = self.time[i-1]
                wall.heat_transfer_coeff = h_loss_guess * current_m_u
                net.reinitialize()
                net.advance(self.time[i])
                return reactor.T - target_T
            
            try:
                sol = root_scalar(residual, bracket=[-10000, 50000], method='brentq')
                self.h_loss_trace[i] = sol.root
            except ValueError:
                self.h_loss_trace[i] = self.h_loss_trace[i-1]
            
            reactor.phase.state = state_backup
            net.initial_time = self.time[i-1]
            wall.heat_transfer_coeff = self.h_loss_trace[i] * current_m_u
            net.reinitialize()
            net.advance(self.time[i])

        print("Phase 1: Tuning completed.\n")

    def evaluate_ignition(self, initial_T_offset=0.0, add_species=None):
        print(f"Phase 2: Reactive simulation (T_offset: {initial_T_offset:+.1f} K)...")
        T_start = self.initial_T + initial_T_offset
        self.gas.state = self.initial_state
        self.gas.TP = T_start, self.initial_P
        
        if add_species:
            current_X = self.gas.X
            for sp, val in add_species.items():
                if sp in self.gas.species_names:
                    current_X[self.gas.species_index(sp)] += val
                else:
                    print(f"Warning: Species {sp} not found in mechanism.")
            self.gas.X = current_X

        reactor, env, wall, net = self._setup_reactor_network(disable_chemistry=False)
        
        T_result = np.zeros_like(self.time)
        T_result[0] = reactor.T
        
        # --- 変更箇所4: 主要な化学種のモル分率を記録する配列の準備 ---
        species_to_track = ['CH4', 'C2H6', 'C3H8', 'O2', 'CO2', 'H2O', 'CO', 'OH', 'CH2O']
        # メカニズムに存在しない種は除外して追跡リストを作成
        self.tracked_species = [sp for sp in species_to_track if sp in self.gas.species_names]
        X_result = np.zeros((len(self.time), len(self.tracked_species)))
        X_result[0, :] = [reactor.phase.X[self.gas.species_index(sp)] for sp in self.tracked_species]
        
        ignition_idx = None
        total_steps = len(self.time) - 1
        print_interval = max(1, total_steps // 10)
        
        # 追加: 前ステップの温度と時間を記憶する変数
        T_prev = reactor.T
        t_prev = self.time[0]
        
        for i in range(1, len(self.time)):
            if i % print_interval == 0 and ignition_idx is None:
                print(f"  Progress: {i}/{total_steps} steps ({(i/total_steps)*100:.0f}%)")

            self.env_gas.TP = self.env_gas.T, self.P_trace[i]
            env.syncState()
            
            if self.m_u_trace[i] >= 1e-9:
                wall.heat_transfer_coeff = self.h_loss_trace[i] * self.m_u_trace[i]
            else:
                wall.heat_transfer_coeff = 0.0
            
            net.reinitialize()
            net.advance(self.time[i])
            T_result[i] = reactor.T
            X_result[i, :] = [reactor.phase.X[self.gas.species_index(sp)] for sp in self.tracked_species]
            
            # --- 変更箇所: 着火判定ロジックの高度化 ---
            # 1. 時間あたりの温度上昇率 [K/s] を計算
            dT_dt = (reactor.T - T_prev) / (self.time[i] - t_prev)
            
            # 2. OHラジカルのモル分率を取得
            X_OH = reactor.phase.X[self.gas.species_index('OH')]
            
            # どちらかの条件（温度の爆発的上昇 または OHの急増）を満たしたら着火と判定
            if ignition_idx is None and (dT_dt > 1e7 or X_OH > 1e-4):
                ignition_idx = i
                ign_ca = self.ca_trace[i]
                print(f"  => Auto-ignition detected at CA = {ign_ca:.1f} deg (dT/dt: {dT_dt:.1e} K/s, OH: {X_OH:.1e})")
                
            # 次のステップのために現在の状態を保存
            T_prev = reactor.T
            t_prev = self.time[i]
                
        if ignition_idx is None:
            print("  => No auto-ignition detected.")
            
        print("Phase 2: Simulation completed.\n")
        return T_result, X_result

    def export_to_csv(self, filename, T_result, X_result):
        """結果をCSVに書き出す"""
        df_out = pd.DataFrame({
            'CrankAngle_deg': self.ca_trace,
            'Time_s': self.time,
            'Pressure_Pa': self.P_trace,
            'Temperature_K': T_result,
            'Target_Temp_K': self.T_target_trace,
            'h_loss_W_kgK': self.h_loss_trace,
            'UA_W_K': self.h_loss_trace * self.m_u_trace
        })
        
        # 化学種のモル分率を列として追加
        for j, sp in enumerate(self.tracked_species):
            df_out[f'X_{sp}'] = X_result[:, j]
            
        df_out.to_csv(filename, index=False)
        print(f"Results exported to {filename}")


# ==========================================
# 実行ブロック
# ==========================================
if __name__ == "__main__":
    test_csv_path = 'dummy_cfd_data.csv'
    
    # テスト用ダミーデータの生成
    if not os.path.exists(test_csv_path):
        print("Generating dummy CFD CSV data for testing...")
        
        # エンジン諸元と時間軸の設定
        rpm = .0
        deg_per_sec = rpm / 60.0 * 360.0  # 1秒あたりのクランク角 [deg/s]
        
        t_arr = np.linspace(0, 0.02, 200)
        t_tdc = 0.01  # 配列の中央をTDC(0°ATDC)とする
        
        # --- 変更箇所: 圧力・燃焼ピークを任意のクランク角に設定 ---
        peak_atdc_deg = 0.0
        t_peak = t_tdc + (peak_atdc_deg / deg_per_sec)  # クランク角を時間に変換
        
        P_init = .0e5  
        # 1. 圧力のピークを 10°ATDC (t_peak) にずらす
        P_arr = P_init + .0e6 * np.exp(-((t_arr - t_peak) / 0.003)**2)
        
        # 2. 未燃質量の消費（正常燃焼）のタイミングも t_peak に合わせる
        # ※実際は圧力ピークの少し前に燃焼重心が来ますが、ここでは同期させます
        m_arr = 0.001 * (1.0 - 0.5 * (1.0 + np.tanh((t_arr - t_peak) / 0.002)))
        
        # 3. 未燃ガス温度波形
        # ※燃焼圧で圧縮される未燃ガスも、ポリトロープの法則に従うため式の変更は不要です
        Tu_arr = .0 * (P_arr / P_init)**0.25 
        
        df_dummy = pd.DataFrame({'Time_s': t_arr, 'Pressure_Pa': P_arr, 'Mass_kg': m_arr, 'Temp_K': Tu_arr})
        df_dummy.to_csv(test_csv_path, index=False)

    # --- モデルのインスタンス化 (天然ガス組成、当量比、回転数を指定) ---
    model = EndGasAutoIgnitionModel(
        #mech_file='gri30.yaml', 
        mech_file='./sandiego20161214_mechCK.yaml',
        initial_T=.0, 
        initial_P=.0e5, 
        fuel_dict={'CH4': 89, 'C2H6': 6, 'C3H8': 4, 'C4H10': 1}, # 比率入力（プログラム内で自動規格化）
        phi=1.0/1,           # 当量比
        rpm=.0,        # エンジン回転数
        start_ca_deg=-90.0,# 解析開始時のクランク角
        T_wall=.0
    )
    hotspot_offset = .0  

    model.load_csv_mode1_direct(filepath=test_csv_path)
    model.tune_heat_loss()
    
    # 1. ベースライン (オリジナル初期温度, オフセット0K)
    print("\n--- Running Baseline Case ---")
    T_base, X_base = model.evaluate_ignition(initial_T_offset=0.0)
    model.export_to_csv('ignition_results_base.csv', T_base, X_base)
    
    # 2. ホットスポット (変数を渡す)
    print(f"\n--- Running Hotspot Case (+{hotspot_offset}K) ---")
    T_hot, X_hot = model.evaluate_ignition(initial_T_offset=hotspot_offset)
    
    # CSVファイル名にも変数を入れて出力
    model.export_to_csv(f'ignition_results_hotspot_plus{hotspot_offset}K.csv', T_hot, X_hot)
    
    # グラフの描画
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # 上段: 温度グラフ
    ax1.plot(model.ca_trace, model.T_target_trace, 'k--', linewidth=2, label='Target Temp (CFD Frozen)')
    ax1.plot(model.ca_trace, T_base, 'b-', linewidth=1.5, label='0D Reactor (Baseline +0K)')
    
    # グラフの凡例(label)に f-string で変数を埋め込む
    ax1.plot(model.ca_trace, T_hot, 'r-', linewidth=1.5, label=f'0D Reactor (Hotspot +{hotspot_offset}K)')
    
    ax1.set_ylabel('Temperature [K]')
    ax1.set_title('0D End-Gas Auto-Ignition Simulation')
    ax1.legend()
    ax1.grid(True)
    
    # 下段: 圧力グラフ
    ax2.plot(model.ca_trace, model.P_trace / 1e5, 'g-', linewidth=2, label='Cylinder Pressure (CFD)')
    ax2.set_xlabel('Crank Angle [deg ATDC]')
    ax2.set_ylabel('Pressure [bar]')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.show()