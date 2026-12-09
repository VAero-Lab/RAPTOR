from raptor.vehicles import VEHICLE_CONFIGS

print("\\begin{table}[h]")
print("\\caption{UAV Operational and Performance Specifications}\\label{tab:uav_specs}")
print("\\begin{tabular}{@{}lccc@{}}")
print("\\toprule")
print("Parameter & VA17 (Light) & VA23 (Workhorse) & VA25 (Range) \\\\")
print("\\midrule")

v17 = VEHICLE_CONFIGS['va17']()
v23 = VEHICLE_CONFIGS['va23']()
v25 = VEHICLE_CONFIGS['va25']()

def r(val): return round(val, 2)

print(f"Empty Mass [kg] & {r(v17.m_tow)} & {r(v23.m_tow)} & {r(v25.m_tow)} \\\\")
print(f"Max Payload [kg] & {r(v17.payload_capacity_kg)} & {r(v23.payload_capacity_kg)} & {r(v25.payload_capacity_kg)} \\\\")
print(f"MTOW [kg] & {r(v17.m_tow_max)} & {r(v23.m_tow_max)} & {r(v25.m_tow_max)} \\\\")
print(f"Battery Energy [Wh] & {r(v17.battery_energy_wh)} & {r(v23.battery_energy_wh)} & {r(v25.battery_energy_wh)} \\\\")
print(f"Wing Area $S_{{ref}}$ [$m^2$] & {r(v17.S_ref)} & {r(v23.S_ref)} & {r(v25.S_ref)} \\\\")
print(f"Wind Rating [Beaufort] & {r(v17.wind_rating_beaufort)} & {r(v23.wind_rating_beaufort)} & {r(v25.wind_rating_beaufort)} \\\\")
print(f"Architecture & Tilt-rotor & Lift+Cruise & Lift+Cruise \\\\")
print("\\botrule")
print("\\end{tabular}")
print("\\end{table}")
