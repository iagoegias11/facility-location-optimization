#Este programa simula cenários para o FLP e exibe um mapa iterativo (Folium)
#Importanto bibliotecas de interesse e realizando configurações de execução / exibição
from geopy.distance import geodesic
from IPython.display import display
import matplotlib.pyplot as plt
from folium import Circle
from numpy import random
from pathlib import Path
import pandas as pd
import numpy as np
import folium
import random
import time
import math
import pulp

cbc_path=r'C:\Users\Iago\anaconda3\Lib\site-packages\pulp\solverdir\cbc\win\i64\cbc.exe'

pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)
pd.set_option('mode.chained_assignment', None)

#FUNÇÕES DO MAIN
#-----------------------------------------------------------------------------------------------------------------------

def Locations_Gen(center, radius, n_customers, n_facilities, customer_radius_factor=0.8):    #dada uma coordenada e um raio, gera m pontos de demanda e n pontos de facilidades
    demand_points = []
    facilities_points = []

    # Converte latitude e longitude de graus para radianos
    latitude = math.radians(center[0])
    longitude = math.radians(center[1])
    customer_radius = radius * customer_radius_factor

    # Geração dos pontos de demanda
    for _ in range(n_customers):
        theta = random.uniform(0, 2 * math.pi)    #Ângulo gerado aleatoriamente
        distance_km = random.uniform(0, customer_radius)    #Distância gerada aleatoriamente
        delta = distance_km / 6371    #Distância de deslocamento em radianos, levando em consideração o raio da Terra

        new_latitude = math.asin(math.sin(latitude) * math.cos(delta) + math.cos(latitude) * math.sin(delta) * math.cos(theta))
        new_longitude = longitude + math.atan2(math.sin(theta) * math.sin(delta) * math.cos(latitude), math.cos(delta) - math.sin(latitude) * math.sin(new_latitude))

        # Converte de volta as coordenadas de radianos para graus
        new_latitude = math.degrees(new_latitude)
        new_longitude = math.degrees(new_longitude)

        demand_points.append((new_latitude, new_longitude))

    # Geração dos pontos de facilidade
    for _ in range(n_facilities):
        theta = random.uniform(0, 2 * math.pi)
        distance_km = random.uniform(0, radius)
        delta = distance_km / 6371

        new_latitude = math.asin(math.sin(latitude) * math.cos(delta) + math.cos(latitude) * math.sin(delta) * math.cos(theta))
        new_longitude = longitude + math.atan2(math.sin(theta) * math.sin(delta) * math.cos(latitude), math.cos(delta) - math.sin(latitude) * math.sin(new_latitude))

        # Converte as coordenadas de radianos para graus
        new_latitude = math.degrees(new_latitude)
        new_longitude = math.degrees(new_longitude)

        facilities_points.append((new_latitude, new_longitude))

    return demand_points, facilities_points

def D_properties(n_customers, demand_points):    #Gera as características dos pontos de demanda
    demand_features = {}
    for customer_id in range(n_customers):
        demand_features[customer_id] = {
            'lat_long': demand_points[customer_id],
            'ritmo_demanda': random.randint(1, 3)
        }

    return demand_features

def F_properties(n_facilities, facilities_points):    #Gera as características quantitativas e qualitativas das facilidades
    facility_features = {}
    radius_list = []

    for facility_id in range(n_facilities):
        x = np.random.exponential(scale=2)    # Valor gerado pela distribuição exponencial
        # Custo da facilidade
        cost = max(1, math.ceil(10 * x))
        # Raio de cobertura
        coverage_radius = 7 + int(cost / 10)
        # Tamanho da facilidade
        if coverage_radius == 7:
            size = 'P'
        elif coverage_radius == 8:
            size = 'M'
        else:
            size = 'G'

        # Define se a facilidade é hub
        hub_value = random.uniform(0, 1)
        if size == 'P':
            if hub_value > 0.9:
                hub = 'S'
            else:
                hub = 'N'
        elif size == 'M':
            if hub_value > 0.5:
                hub = 'S'
            else:
                hub = 'N'
        else:
            if hub_value > 0.2:
                hub = 'S'
            else:
                hub = 'N'

        # Define o porte do estacionamento
        parking_value = random.uniform(0, 1)
        if size == 'P':
            if parking_value > 0.6:
                parking = 'N'
            elif parking_value > 0.1:
                parking = 'P'
            else:
                parking = 'M'
        elif size == 'M':
            if parking_value > 0.8:
                parking = 'N'
            elif parking_value > 0.5:
                parking = 'P'
            elif parking_value > 0.2:
                parking = 'M'
            else:
                parking = 'G'
        else:
            if parking_value > 0.9:
                parking = 'N'
            elif parking_value > 0.7:
                parking = 'P'
            elif parking_value > 0.3:
                parking = 'M'
            else:
                parking = 'G'

        # Capacidade de atendimento
        service_capacity = 20000 + int(1200 * cost)
        facility_features[facility_id] = {
            'custo': cost,
            'raio': coverage_radius,
            'tam': size,
            'hub': hub,
            'estacionamento': parking,
            'capacidade_atd': service_capacity,
            'lat_long': facilities_points[facility_id]
        }

        radius_list.append(coverage_radius)

    return facility_features, radius_list

def D_prep(demand_features, facility_features):    #Cria os DataFrames dos pontos de demanda, das facilidades, das distâncias e dos possíveis atendimentos.
    # DataFrame dos pontos de demanda
    df_d = pd.DataFrame.from_dict(demand_features, orient='index')
    df_d[['latitude', 'longitude']] = pd.DataFrame(df_d['lat_long'].tolist(), index=df_d.index)
    df_d.drop(columns='lat_long', inplace=True)

    # DataFrame das facilidades
    df_f = pd.DataFrame.from_dict(facility_features, orient='index')
    df_f[['latitude', 'longitude']] = pd.DataFrame(df_f['lat_long'].tolist(), index=df_f.index)
    df_f.drop(columns='lat_long', inplace=True)

    # Matrizes de distância e atendimento
    df_dist = pd.DataFrame( 0.0, index=df_d.index, columns=df_f.index)
    df_atd = pd.DataFrame( 0.0, index=df_d.index, columns=df_f.index)
    for customer_id, customer in df_d.iterrows():
        customer_coordinates = (customer['latitude'], customer['longitude'])
        for facility_id, facility in df_f.iterrows():
            facility_coordinates = (facility['latitude'], facility['longitude'])
            distance = geodesic(customer_coordinates, facility_coordinates).km
            df_dist.at[customer_id, facility_id] = distance
            if distance <= facility['raio']:
                df_atd.at[customer_id, facility_id] = distance

    return df_dist, df_atd, df_d, df_f

def Sol_inicial(initial_solution, max_attempts, n_facilities, df_dist, df_dist_norm, df_atd, df_d, df_f, B, model_config, kts, k_dist):
    # Gera uma solução inicial viável.
    feasible = False
    coverage = 0
    satisfaction = 0
    total_cost = 0
    df_solution = None
    activation_vector = []

    evaluations = 0
    feasible_evaluations = 0
    infeasible_evaluations = 0
    if initial_solution is not None:
        if len(initial_solution) != n_facilities:
            raise ValueError("O tamanho de initial_solution deve ser igual ao número de facilidades.")
        if any(value not in [0, 1] for value in initial_solution):
            raise ValueError("initial_solution deve conter apenas valores 0 e 1.")

    while evaluations < max_attempts and not feasible:
        if evaluations == 0 and initial_solution is not None:
            activation_vector = initial_solution.copy()
        else:
            activation_vector = np.random.choice([0, 1], size=n_facilities).tolist()

        (feasible, coverage, satisfaction, total_cost, df_solution) = D_relation(df_dist=df_dist, df_dist_norm=df_dist_norm, kts=kts, k_dist=k_dist, df_atd=df_atd, df_d=df_d, df_f=df_f, activation_vector=activation_vector, B=B, model_config=model_config, rho_max=0.95, print_results=False, show_tables=False)
        evaluations += 1

        if feasible:
            feasible_evaluations += 1
        else:
            infeasible_evaluations += 1

    #Fallback de ativar apenas uma facilidade
    if not feasible:
        facility_indices = np.random.permutation(n_facilities)
        for facility_index in facility_indices:
            activation_vector = [0] * n_facilities
            activation_vector[facility_index] = 1
            (feasible, coverage, satisfaction, total_cost, df_solution) = D_relation(df_dist=df_dist, df_dist_norm=df_dist_norm, kts=kts, k_dist=k_dist, df_atd=df_atd, df_d=df_d, df_f=df_f, activation_vector=activation_vector, B=B, model_config=model_config, rho_max=0.95, print_results=False, show_tables=False)
            evaluations += 1
            if feasible:
                feasible_evaluations += 1
                break
            else:
                infeasible_evaluations += 1

    initialization_metrics = {
        'evaluations': evaluations,
        'feasible_solutions': feasible_evaluations,
        'infeasible_solutions': infeasible_evaluations
    }

    return (
        feasible,
        coverage,
        satisfaction,
        total_cost,
        df_solution,
        activation_vector,
        initialization_metrics
    )

def Standardize_DF_Solution(df_solution):   #Padroniza o dataframe df_solution
    desired_columns = ['custo', 'raio', 'tam', 'hub', 'estacionamento', 'capacidade_atd', 'ritmo_demanda', 'TS', 'TS_norm', 'dist_média', 'tempo_dist', 'satisfacao_base', 'ativa', 'latitude', 'longitude']
    for column in desired_columns:
        if column not in df_solution.columns:
            df_solution[column] = np.nan
    df_solution = df_solution[desired_columns]

    return df_solution

def D_relation(df_dist, df_dist_norm, kts, k_dist, df_atd, df_d, df_f, activation_vector, B, model_config, rho_max=0.95, print_results=False, show_tables=False):    #Avalia uma solução do problema de localização de facilidades
    activation = pd.Series(activation_vector, index=df_atd.columns, dtype=int)

    # 1) Aplicação do vetor de ativação
    # Facilidades desativadas ficam zeradas na matriz de atendimento
    df_atd_active = df_atd.multiply(activation, axis=1)

    # 2) Probabilidades de atendimento
    if model_config['use_preference']:
        # Preferência inversamente proporcional à distância
        alpha = 1
        df_prob = df_atd_active.copy()
        df_prob = df_prob.applymap(lambda distance: (0.0 if distance == 0 else 1.0 / (distance ** alpha)))
    else:
        # Sem preferência ---> demanda distribuída uniformemente entre as facilidades
        df_prob = (df_atd_active > 0).astype(float)

    probability_sum = df_prob.sum(axis=1)
    df_prob = df_prob.div(probability_sum.replace(0, np.nan), axis=0)
    df_prob.fillna(0.0, inplace=True)

    # 3) Ritmos de chegada
    # lambda_ij = p_ij * lambda_i
    df_arrival_rates = df_prob.multiply(df_d['ritmo_demanda'], axis=0)
    # lambda_j
    total_arrival_rates = (df_arrival_rates.sum(axis=0))

    # 4) DataFrame da solução
    df_solution = df_f.copy()
    df_solution['ritmo_demanda'] = (total_arrival_rates.reindex(df_solution.index).fillna(0.0))
    df_solution['ativa'] = pd.Series(activation_vector, index=df_solution.index, dtype=int)
    active_mask = (df_solution['ativa'] == 1)

    # 5) Estabilidade / capacidade
    stable_mask = (active_mask & (df_solution['ritmo_demanda'] < df_solution['capacidade_atd']))
    unstable_mask = (active_mask & (df_solution['ritmo_demanda'] >= df_solution['capacidade_atd']))

    # 6) Teoria das filas
    df_solution['TS'] = 0.0
    df_solution['TS_norm'] = 0.0
    if model_config['use_queue']:
        # Tempo médio no sistema M/M/1
        df_solution.loc[stable_mask, 'TS'] = (1.0 / (df_solution.loc[stable_mask, 'capacidade_atd'] - df_solution.loc[stable_mask, 'ritmo_demanda']))
        # Facilidades instáveis
        df_solution.loc[unstable_mask, 'TS'] = np.inf
        # Limites fixos de normalização por facilidade
        mu = df_solution.loc[stable_mask, 'capacidade_atd']
        TS_min = 1.0 / mu
        TS_max = 1.0 / (mu * (1.0 - rho_max))
        # Normalização inversa (TS_min -> 1 | TS_max -> 0
        TS_norm = ((TS_max - df_solution.loc[stable_mask, 'TS']) / (TS_max - TS_min))
        # Valores fora do intervalo de referência são truncados
        df_solution.loc[stable_mask, 'TS_norm'] = (TS_norm.clip(lower=0.0, upper=1.0))

    df_solution['utilizacao'] = 0.0
    df_solution.loc[active_mask, 'utilizacao'] = (df_solution.loc[active_mask, 'ritmo_demanda'] / df_solution.loc[active_mask, 'capacidade_atd'])

    # 7) Distância média por facilidade ponderada pelo ritmo de demanda efetivamente direcionado para cada facilidade.
    df_solution['dist_média'] = np.nan
    for j in df_solution.index:
        total_demand_j = df_arrival_rates[j].sum()
        if total_demand_j > 0:
            weighted_distance = (df_arrival_rates[j] * df_dist[j]).sum()
            df_solution.loc[j, 'dist_média'] = (weighted_distance / total_demand_j)

    # Mantendo a regra original de conversão distância -> tempo
    df_solution['tempo_dist'] = (df_solution['dist_média'] * 3)

    # 8) Componente qualitativo da satisfação
    qualitative_satisfaction = pd.Series(0.0, index=df_solution.index)
    if model_config['use_qualitative']:
        # Tamanho
        size_satisfaction = {'P': 0.05, 'M': 0.07, 'G': 0.10}
        qualitative_satisfaction += (df_solution['tam'].map(size_satisfaction).fillna(0.0))

        # Hub
        hub_satisfaction = {'S': 0.20,'N': 0.00}
        qualitative_satisfaction += (df_solution['hub'].map(hub_satisfaction).fillna(0.0))

        # Estacionamento
        parking_satisfaction = {'N': 0.00, 'P': 0.10, 'M': 0.15, 'G': 0.20}
        qualitative_satisfaction += (df_solution['estacionamento'].map(parking_satisfaction).fillna(0.0))

    # 9) Componente da teoria das filas
    if model_config['use_queue']:
        queue_satisfaction = (kts * df_solution['TS_norm'])
    else:
        queue_satisfaction = pd.Series(0.0, index=df_solution.index)

    # Satisfação associada à facilidade
    facility_satisfaction = (qualitative_satisfaction + queue_satisfaction)
    df_solution['satisfacao_base'] = (facility_satisfaction)

    # 10) Componente da distância
    if model_config['use_distance']:
        distance_satisfaction = (k_dist * df_dist_norm)
    else:
        distance_satisfaction = pd.DataFrame(0.0, index=df_dist_norm.index, columns=df_dist_norm.columns)

    # 11) Satisfação cliente-facilidade
    satisfaction_factor = (distance_satisfaction + facility_satisfaction)
    df_sij = (df_arrival_rates * satisfaction_factor)
    # Satisfação de cada cliente
    customer_satisfaction = (df_sij.sum(axis=1))

    # Penalidade por cliente não atendido
    uncovered_mask = (probability_sum == 0)
    customer_satisfaction.loc[uncovered_mask] = (-df_d.loc[uncovered_mask,'ritmo_demanda'])

    # 13) Satisfação global
    total_satisfaction = (customer_satisfaction.sum())

    # 14) Cobertura
    covered_customers = (~uncovered_mask).sum()
    coverage = (covered_customers / len(df_d))

    # 15) Custo
    total_cost = df_solution.loc[active_mask, 'custo'].sum()

    # 16) Viabilidade
    budget_feasible = (total_cost <= B)
    # A capacidade continua sendo uma restrição mesmo quando a teoria das filas é removida
    capacity_feasible = (not unstable_mask.any())
    feasible = (budget_feasible and capacity_feasible)

    # 17) Organização do DataFrame
    df_solution = Standardize_DF_Solution(df_solution)

    # 18) Exibição opcional
    if print_results:
        print('---------------\n')

        print('Configuração do modelo:')
        print(model_config, '\n')

        print('Vetor de ativação:')
        print(activation_vector, '\n')

        print('Satisfação global:')
        print(total_satisfaction, '\n')

        print('Cobertura:')
        print(coverage, '\n')

        print('Custo total:')
        print(total_cost, '\n')

        print('Solução viável:')
        print(feasible, '\n')

        if show_tables:
            print('Matriz de distâncias:')
            print(df_dist, '\n')

            print('Matriz de distâncias normalizadas:')
            print(df_dist_norm, '\n')

            print('Matriz de atendimento ativa:')
            print(df_atd_active, '\n')

            print('Matriz de probabilidades:')
            print(df_prob, '\n')

            print('Matriz de ritmos de chegada:')
            print(df_arrival_rates, '\n')

            print('Dados das facilidades:')
            print(df_solution, '\n')

            print('Satisfação cliente-facilidade:')
            print(df_sij, '\n')

            print('Satisfação por cliente:')
            print(customer_satisfaction, '\n')

    return (feasible, coverage, total_satisfaction, total_cost, df_solution)


def Save_Instance(df_dist, df_atd, df_d, df_f, directory='data'):    #Salva as configurações, quando for criar uma nova instância do problema
    output_directory = Path(directory)

    # Cria o diretório caso ele ainda não exista
    output_directory.mkdir(parents=True, exist_ok=True)

    df_dist.to_csv(output_directory / 'df_dist.csv', index=False)
    df_atd.to_csv(output_directory / 'df_atd.csv', index=False)
    df_d.to_csv(output_directory / 'df_d.csv', index=False)
    df_f.to_csv(output_directory / 'df_f.csv', index=False)

    print(f'Instância salva no diretório: '
        f'{output_directory.resolve()}')

def Load_Instance(directory='data'):  # Importa as configurações de uma instância previamente salva
    input_directory = Path(directory)
    file_paths = {
        'df_dist': input_directory / 'df_dist.csv',
        'df_atd': input_directory / 'df_atd.csv',
        'df_d': input_directory / 'df_d.csv',
        'df_f': input_directory / 'df_f.csv'
    }

    df_dist = pd.read_csv(file_paths['df_dist'])
    df_atd = pd.read_csv(file_paths['df_atd'])
    df_d = pd.read_csv(file_paths['df_d'])
    df_f = pd.read_csv(file_paths['df_f'])

    # Converte as colunas das matrizes para inteiros - quando representam os identificadores das facilidades
    df_dist.columns = df_dist.columns.astype(int)
    df_atd.columns = df_atd.columns.astype(int)

    # Garante que os índices sejam inteiros
    df_dist.index = df_dist.index.astype(int)
    df_atd.index = df_atd.index.astype(int)
    df_d.index = df_d.index.astype(int)
    df_f.index = df_f.index.astype(int)

    demand_points = list(zip(df_d['latitude'], df_d['longitude']))
    facilities_points = list(zip(df_f['latitude'], df_f['longitude']))
    radius_list = df_f['raio'].tolist()

    print(f"Instância importada do diretório: {input_directory.resolve()}")

    return (df_dist, df_atd, df_d, df_f, demand_points, facilities_points, radius_list)


def Map_Plot(demand_points, facilities_points, radius_list, activation_vector, map_name='FLP', show_inactive=False, save_html=True):    #Função responsável por plotar o mapa com a configuração informada
    # Utiliza todos os pontos para determinar inicialmente o centro do mapa
    all_points = demand_points + facilities_points

    center_latitude = sum(point[0] for point in all_points) / len(all_points)
    center_longitude = sum(point[1] for point in all_points) / len(all_points)

    this_map = folium.Map(location=(center_latitude, center_longitude), zoom_start=10, prefer_canvas=True)

    # Pontos de demanda
    for customer_id, point in enumerate(demand_points):
        folium.CircleMarker(
            location=point,
            radius=1,
            color='blue',
            fill=True,
            fill_color='blue',
            fill_opacity=0.7,
            weight=1,
            tooltip=f'Cliente {customer_id}').add_to(this_map)

    # Facilidades
    for facility_id, point in enumerate(facilities_points):
        is_active = activation_vector[facility_id] == 1
        if is_active:
            folium.Marker(
                location=point,
                tooltip=f'Facilidade {facility_id} - Ativa',
                icon=folium.Icon(
                    color='red',
                    icon='building',
                    prefix='fa'
                )).add_to(this_map)

            Circle(
                location=point,
                radius=radius_list[facility_id] * 1000,
                color='green',
                fill=False,
                weight=1,
                tooltip=(
                    f'Facilidade {facility_id} | '
                    f'Raio: {radius_list[facility_id]} km'
                )).add_to(this_map)

        elif show_inactive:
            folium.Marker(
                location=point,
                tooltip=f'Facilidade {facility_id} - Desativada',
                icon=folium.Icon(
                    color='gray',
                    icon='building',
                    prefix='fa'
                )).add_to(this_map)

    # Ajusta o enquadramento para incluir todos os pontos
    this_map.fit_bounds(all_points)
    if save_html:
        this_map.save(f'{map_name}.html')

    return this_map

def Show_Result(method_name, best_solution, metrics, demand_points, facilities_points, radius_list, show_maps=True):    #Função responsável por padronizar as saídas de prints no main
    print(f'\n{method_name}-----------')
    print('Satisfação:', best_solution['satisfaction'])
    print('Cobertura:', best_solution['coverage'])
    print('Custo:', best_solution['total_cost'])
    print('Vetor de ativação:', best_solution['activation_vector'])

    if 'execution_time' in metrics:
        print('Tempo de execução:', metrics['execution_time'])

    # Remove objetos complexos da tabela-resumo
    simple_metrics = {key: value for key, value in metrics.items() if not isinstance(value, (pd.DataFrame, pd.Series, list, dict))}
    df_metrics = pd.DataFrame([simple_metrics])
    display(df_metrics)
    if show_maps:
        solution_map = Map_Plot(demand_points=demand_points, facilities_points=facilities_points, radius_list=radius_list, activation_vector=best_solution['activation_vector'], map_name=f'FLP_{method_name}_solution', show_inactive = True, save_html = True)
        display(solution_map)

def Save_Experiment(best_solution_sa, sa_history, sa_metrics, best_solution_ga, ga_history, ga_metrics, S_full_sa, S_full_ga, best_solution_milp3=None, milp3_metrics=None, filename='experimento_001.xlsx'):
    # Cria o diretório de resultados
    output_dir = Path('results')
    output_dir.mkdir(parents=True, exist_ok=True)

    filepath = output_dir / filename

    # Resumo das melhores soluções
    df_summary = pd.DataFrame([
        {
            'algoritmo': 'SA',
            'satisfacao': best_solution_sa['satisfaction'],
            'cobertura': best_solution_sa['coverage'],
            'custo': best_solution_sa['total_cost'],
            'facilidades_ativas': sum(best_solution_sa['activation_vector']
            )
        },
        {
            'algoritmo': 'GA',
            'satisfacao': best_solution_ga['satisfaction'],
            'cobertura': best_solution_ga['coverage'],
            'custo': best_solution_ga['total_cost'],
            'facilidades_ativas': sum(best_solution_ga['activation_vector']
            )
        }
    ])

    # Métricas dos algoritmos e resultados das melhores soluções
    df_metrics = pd.DataFrame([
        {
            'algoritmo': 'SA',
            'S_opt': best_solution_sa['satisfaction'],
            'S_full': S_full_sa,
            'custo': best_solution_sa['total_cost'],
            'cobertura': best_solution_sa['coverage'],
            'vetor_ativacao': str(
                best_solution_sa['activation_vector']
            ),
            **sa_metrics
        },
        {
            'algoritmo': 'GA',
            'S_opt': best_solution_ga['satisfaction'],
            'S_full': S_full_ga,
            'custo': best_solution_ga['total_cost'],
            'cobertura': best_solution_ga['coverage'],
            'vetor_ativacao': str(
                best_solution_ga['activation_vector']
            ),
            **ga_metrics
        }
    ])

    if best_solution_milp3 is not None:
        milp3_row = {
            'algoritmo': 'MILP3',
            'S_opt': None,
            'S_full': best_solution_milp3['satisfaction'],
            'custo': best_solution_milp3['total_cost'],
            'cobertura': best_solution_milp3['coverage'],
            'vetor_ativacao': str(
                best_solution_milp3['activation_vector']
            ),
            'execution_time': milp3_metrics['execution_time'],
            'iterations': milp3_metrics['iterations'],
            'solver_time': milp3_metrics['solver_time']
        }

        df_metrics = pd.concat(
            [df_metrics, pd.DataFrame([milp3_row])],
            ignore_index=True
        )

    # Exportação
    with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
        df_summary.to_excel(writer, sheet_name='Resumo', index=False)
        df_metrics.to_excel(writer, sheet_name='Metricas', index=False)
        best_solution_sa['df_solution'].to_excel(writer, sheet_name='Solucao_SA')
        best_solution_ga['df_solution'].to_excel(writer, sheet_name='Solucao_GA')
        pd.DataFrame(sa_history).to_excel(writer, sheet_name='Historico_SA', index=False)
        pd.DataFrame(ga_history).to_excel(writer, sheet_name='Historico_GA', index=False)

        if best_solution_milp3 is not None:
            best_solution_milp3['df_solution'].to_excel(writer, sheet_name='Solucao_MILP3')
            milp3_metrics['df_iteration_history'].to_excel(writer, sheet_name='Historico_MILP3', index=False)

    print(f'\nResultados salvos em: {filepath}')

# SIMULATED ANNEALING
# ----------------------------------------------------------------------------------------------------------------------

def Get_Neighbor(activation_vector):
    neighbor = activation_vector.copy()
    facility_id = random.randrange(len(neighbor))
    neighbor[facility_id] = 1 - neighbor[facility_id]
    return neighbor

def Simulated_Annealing(initial_satisfaction, initial_coverage, initial_cost, initial_df_solution,
                        initial_activation_vector, max_attempts, initial_temperature, cooling_rate, df_dist,
                        df_dist_norm, df_atd, df_d, df_f, B, model_config, kts,
                        k_dist, initialization_metrics):  # Maximiza a satisfação global utilizando Simulated Annealing.
    start_time = time.time()

    # Solução atual
    current_activation_vector = initial_activation_vector.copy()
    current_satisfaction = initial_satisfaction
    # Melhor solução encontrada
    best_activation_vector = initial_activation_vector.copy()
    best_satisfaction = initial_satisfaction
    best_coverage = initial_coverage
    best_cost = initial_cost
    best_df_solution = initial_df_solution.copy()
    # Parâmetros do algoritmo
    temperature = initial_temperature
    attempts = 0
    iteration = 0
    # Contadores
    evaluations = 0
    feasible_solutions = 0
    infeasible_solutions = 0
    accepted_solutions = 0
    rejected_solutions = 0
    accepted_better = 0
    accepted_worse = 0
    accepted_equal = 0
    best_improvements = 0
    # Histórico
    iteration_history = [0]
    current_satisfaction_history = [initial_satisfaction]
    best_satisfaction_history = [initial_satisfaction]
    temperature_history = [initial_temperature]

    # Simulated Annealing
    while attempts < max_attempts:
        neighbor = Get_Neighbor(current_activation_vector)  # Gera solução vizinha
        evaluations += 1
        (feasible, coverage, satisfaction, total_cost, df_solution) = D_relation(df_dist=df_dist,
                                                                                 df_dist_norm=df_dist_norm, kts=kts,
                                                                                 k_dist=k_dist, df_atd=df_atd,
                                                                                 df_d=df_d, df_f=df_f,
                                                                                 activation_vector=neighbor, B=B,
                                                                                 model_config=model_config,
                                                                                 rho_max=0.95,
                                                                                 print_results=False,
                                                                                 show_tables=False)  # Avalia solução vizinha
        if not feasible:
            infeasible_solutions += 1
            attempts += 1
            #print('solução', current_activation_vector, 'Tentativa', neighbor, feasible, coverage, satisfaction, total_cost, 0)
            continue
        feasible_solutions += 1

        delta = (satisfaction - current_satisfaction)
        # Probabilidade de aceitação
        if delta >= 0:
            acceptance_probability = 1.0
        else:
            acceptance_probability = math.exp(delta / temperature)
        # print('solução', current_activation_vector, 'Tentativa', neighbor, feasible, coverage, satisfaction, total_cost, acceptance_probability)

        random_number = random.random()
        # Aceitação da solução
        if random_number < acceptance_probability:
            accepted_solutions += 1
            if delta > 0:
                accepted_better += 1
            elif delta < 0:
                accepted_worse += 1
            else:
                accepted_equal += 1
            current_activation_vector = neighbor
            current_satisfaction = satisfaction
            attempts = 0
            # print('nova solução!')
        else:
            rejected_solutions += 1
            attempts += 1

        # Atualização da melhor solução
        if satisfaction > best_satisfaction:
            best_activation_vector = neighbor.copy()
            best_satisfaction = satisfaction
            best_coverage = coverage
            best_cost = total_cost
            best_df_solution = df_solution.copy()
            best_improvements += 1

        # Histórico
        iteration += 1
        iteration_history.append(iteration)
        current_satisfaction_history.append(current_satisfaction)
        best_satisfaction_history.append(best_satisfaction)

        # Resfriamento
        temperature *= cooling_rate
        temperature_history.append(temperature)

    execution_time = time.time() - start_time
    # Resultados
    best_solution = {
        'activation_vector': best_activation_vector,
        'satisfaction': best_satisfaction,
        'coverage': best_coverage,
        'total_cost': best_cost,
        'df_solution': best_df_solution
    }

    history = {
        'iteration': iteration_history,
        'current_satisfaction': current_satisfaction_history,
        'best_satisfaction': best_satisfaction_history
    }

    metrics = {
        'iterations': iteration,
        'evaluations': evaluations,
        'feasible_solutions': feasible_solutions,
        'infeasible_solutions': infeasible_solutions,
        'accepted_solutions': accepted_solutions,
        'rejected_solutions': rejected_solutions,
        'accepted_better': accepted_better,
        'accepted_worse': accepted_worse,
        'accepted_equal': accepted_equal,
        'best_improvements': best_improvements,
        'initial_satisfaction': initial_satisfaction,
        'best_satisfaction': best_satisfaction,
        'satisfaction_improvement': (best_satisfaction - initial_satisfaction),
        'initial_temperature': initial_temperature,
        'final_temperature': temperature,
        'execution_time': execution_time
    }

    # Métricas adicionais
    metrics['feasibility_rate'] = (feasible_solutions / evaluations if evaluations > 0 else 0)
    metrics['acceptance_rate'] = (accepted_solutions / feasible_solutions if feasible_solutions > 0 else 0)
    metrics['worse_acceptance_rate'] = (accepted_worse / accepted_solutions if accepted_solutions > 0 else 0)
    metrics['active_facilities'] = sum(best_activation_vector)

    metrics['initialization_evaluations'] = (initialization_metrics['evaluations'])
    metrics['search_evaluations'] = evaluations
    metrics['total_evaluations'] = (initialization_metrics['evaluations'] + evaluations)
    metrics['total_feasible_evaluations'] = (initialization_metrics['feasible_solutions'] + feasible_solutions)
    metrics['total_infeasible_evaluations'] = (initialization_metrics['infeasible_solutions'] + infeasible_solutions)

    return best_solution, history, metrics

def Plot_SA(history):  # Plota a evolução da satisfação durante o Simulated Annealing.
    plt.figure(figsize=(10, 6))
    plt.plot(history['iteration'], history['current_satisfaction'], label='Atual', alpha=0.7)
    plt.plot(history['iteration'], history['best_satisfaction'], label='Melhor', linewidth=2)
    plt.title('Satisfação Global x Iterações')
    plt.xlabel('Iteração')
    plt.ylabel('Satisfação Global')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

# ALGORITMO GENÉTICO
# ----------------------------------------------------------------------------------------------------------------------

def Generate_Initial_Population(population_size, n_facilities, df_dist, df_dist_norm, df_atd, df_d, df_f, B, model_config, kts, k_dist, max_attempts_per_individual=100):
    population = []
    initial_evaluations = 0
    initial_feasible = 0
    initial_infeasible = 0

    while len(population) < population_size:
        individual_attempts = 0
        feasible = False
        while (individual_attempts < max_attempts_per_individual and not feasible):
            individual = np.random.choice([0, 1], size=n_facilities).tolist()
            (feasible, coverage, satisfaction, total_cost, df_solution) = D_relation(df_dist=df_dist, df_dist_norm=df_dist_norm, kts=kts, k_dist=k_dist, df_atd=df_atd, df_d=df_d, df_f=df_f, activation_vector=individual, B=B, model_config=model_config, rho_max=0.95, print_results=False, show_tables=False)
            initial_evaluations += 1
            individual_attempts += 1
            if feasible:
                initial_feasible += 1
            else:
                initial_infeasible += 1

        if not feasible:
            # Fallback: tenta soluções com apenas uma facilidade ativa
            facility_indices = np.random.permutation(n_facilities)
            for facility_index in facility_indices:
                individual = [0] * n_facilities
                individual[facility_index] = 1
                (feasible, coverage, satisfaction, total_cost, df_solution) = D_relation(df_dist=df_dist, df_dist_norm=df_dist_norm, kts=kts, k_dist=k_dist, df_atd=df_atd, df_d=df_d, df_f=df_f, activation_vector=individual, B=B, model_config=model_config, rho_max=0.95, print_results=False, show_tables=False)
                initial_evaluations += 1
                if feasible:
                    initial_feasible += 1
                    break
                else:
                    initial_infeasible += 1

            if not feasible:
                raise RuntimeError("Não foi possível gerar um indivíduo viável, mesmo ativando apenas uma facilidade.")

        population.append(individual)

    initialization_metrics = {
        'evaluations': initial_evaluations,
        'feasible_solutions': initial_feasible,
        'infeasible_solutions': initial_infeasible}

    return population, initialization_metrics

def Evaluate_Population(population, df_dist, df_dist_norm, df_atd, df_d, df_f, B, model_config, kts,
                        k_dist):  # Avalia todos os indivíduos da população.
    evaluated_population = []
    evaluations = 0
    for individual in population:
        (feasible, coverage, satisfaction, total_cost, df_solution) = D_relation(df_dist=df_dist,
                                                                                 df_dist_norm=df_dist_norm, kts=kts,
                                                                                 k_dist=k_dist, df_atd=df_atd,
                                                                                 df_d=df_d, df_f=df_f,
                                                                                 activation_vector=individual, B=B,
                                                                                 model_config=model_config,
                                                                                 rho_max=0.95,
                                                                                 print_results=False,
                                                                                 show_tables=False)

        if feasible:
            fitness = satisfaction
        else:
            fitness = -np.inf

        evaluated_population.append({
            'individual': individual.copy(),
            'fitness': fitness,
            'satisfaction': satisfaction,
            'coverage': coverage,
            'total_cost': total_cost,
            'feasible': feasible,
            'df_solution': df_solution
        })

        evaluations += 1

    return evaluated_population, evaluations

def Tournament_Selection(evaluated_population,
                         tournament_size=3):  # Função responsável por selecionar os pais que irão popular a próxima geração
    competitors = random.sample(evaluated_population, tournament_size)
    winner = max(competitors, key=lambda individual: individual['fitness'])

    return winner['individual'].copy()

def Crossover(parent_1, parent_2, crossover_rate):  # Realiza o crossover de um ponto entre dois indivíduos
    child_1 = parent_1.copy()
    child_2 = parent_2.copy()

    if random.random() < crossover_rate:
        crossover_point = random.randint(1, len(parent_1) - 1)
        child_1 = (parent_1[:crossover_point] + parent_2[crossover_point:])
        child_2 = (parent_2[:crossover_point] + parent_1[crossover_point:])

    return child_1, child_2

def Mutation(individual, mutation_rate):  # Aplica a mutação binária em um indivíduo
    mutated_individual = individual.copy()
    for gene_id in range(len(mutated_individual)):
        if random.random() < mutation_rate:
            mutated_individual[gene_id] = (1 - mutated_individual[gene_id])

    return mutated_individual

def Get_Elite(evaluated_population,
              elite_size):  # Aplica o elitismo, isto é, seleciona os melhores indivíduos para irem automáticamente para a próxima geração
    sorted_population = sorted(evaluated_population, key=lambda individual: individual['fitness'], reverse=True)
    elite = [individual['individual'].copy() for individual in sorted_population[:elite_size]]

    return elite

def Generate_Next_Population(evaluated_population, population_size, tournament_size, crossover_rate, mutation_rate,
                             elite_size):  # Gera a próxima população do Algoritmo Genético.
    # Preserva os melhores indivíduos
    new_population = Get_Elite(evaluated_population, elite_size)  # Elistismo

    # Gera os demais indivíduos
    while len(new_population) < population_size:
        # Torneio - seleção dos pais
        parent_1 = Tournament_Selection(evaluated_population, tournament_size)
        parent_2 = Tournament_Selection(evaluated_population, tournament_size)

        # Crossover - geração dos filhos
        child_1, child_2 = Crossover(parent_1, parent_2, crossover_rate)
        child_1 = Mutation(child_1, mutation_rate)  # mutação
        child_2 = Mutation(child_2, mutation_rate)  # mutação

        new_population.append(child_1)
        if len(new_population) < population_size:
            new_population.append(child_2)

    return new_population

def Genetic_Algorithm(population_size, n_generations, crossover_rate, mutation_rate, elite_size, tournament_size,
                      n_facilities, df_dist, df_dist_norm, df_atd, df_d, df_f, B, model_config, kts, k_dist,
                      max_attempts_per_individual=100,
                      max_generations_without_improvement=20):  # Maximiza a satisfação global utilizando Algoritmo Genético.
    start_time = time.time()

    # 1) Geração da população inicial
    population, initialization_metrics = Generate_Initial_Population(population_size=population_size, n_facilities=n_facilities, df_dist=df_dist, df_dist_norm=df_dist_norm, df_atd=df_atd, df_d=df_d, df_f=df_f, B=B, model_config=model_config, kts=kts, k_dist=k_dist, max_attempts_per_individual=max_attempts_per_individual)

    # 2) Avaliação da população inicial
    evaluated_population, initial_evaluations = Evaluate_Population(population=population, df_dist=df_dist,
                                                                    df_dist_norm=df_dist_norm, df_atd=df_atd,
                                                                    df_d=df_d, df_f=df_f, B=B,
                                                                    model_config=model_config, kts=kts,
                                                                    k_dist=k_dist)
    total_evaluations = initial_evaluations

    # 3) Melhor indivíduo da população inicial
    best_individual = max(evaluated_population, key=lambda individual: individual['fitness'])
    best_solution = {
        'activation_vector': best_individual['individual'].copy(),
        'satisfaction': best_individual['satisfaction'],
        'coverage': best_individual['coverage'],
        'total_cost': best_individual['total_cost'],
        'df_solution': best_individual['df_solution'].copy()
    }

    # 4) Métricas iniciais
    feasible_count = sum(individual['feasible'] for individual in evaluated_population)
    feasible_solutions = feasible_count
    infeasible_solutions = (population_size - feasible_count)
    initial_diversity = (
    len({tuple(individual['individual']) for individual in evaluated_population}) / population_size)

    # 5) Histórico inicial
    generation_history = [0]
    best_satisfaction_history = [best_solution['satisfaction']]
    feasible_fitness = [individual['fitness'] for individual in evaluated_population if
                        np.isfinite(individual['fitness'])]
    if feasible_fitness:
        initial_mean_satisfaction = np.mean(feasible_fitness)
    else:
        initial_mean_satisfaction = np.nan
    mean_satisfaction_history = [initial_mean_satisfaction]
    diversity_history = [initial_diversity]

    best_improvements = 0
    generations_without_improvement = 0

    # 6) Evolução das gerações
    for generation in range(1, n_generations + 1):
        # Geração da nova população
        population = Generate_Next_Population(evaluated_population=evaluated_population,
                                              population_size=population_size, tournament_size=tournament_size,
                                              crossover_rate=crossover_rate, mutation_rate=mutation_rate,
                                              elite_size=elite_size)
        # Avaliação da nova população
        evaluated_population, evaluations = Evaluate_Population(population=population, df_dist=df_dist,
                                                                df_dist_norm=df_dist_norm, df_atd=df_atd, df_d=df_d,
                                                                df_f=df_f, B=B, model_config=model_config, kts=kts,
                                                                k_dist=k_dist)
        total_evaluations += evaluations
        feasible_count = sum(individual['feasible'] for individual in evaluated_population)
        infeasible_count = (population_size - feasible_count)
        feasible_solutions += feasible_count
        infeasible_solutions += infeasible_count
        generation_best = max(evaluated_population, key=lambda individual: individual['fitness'])
        if (generation_best['fitness'] > best_solution['satisfaction']):
            best_solution = {
                'activation_vector':
                    generation_best['individual'].copy(),
                'satisfaction':
                    generation_best['satisfaction'],
                'coverage':
                    generation_best['coverage'],
                'total_cost':
                    generation_best['total_cost'],
                'df_solution':
                    generation_best['df_solution'].copy()
            }
            best_improvements += 1
            generations_without_improvement = 0
        else:
            generations_without_improvement += 1

        feasible_fitness = [individual['fitness'] for individual in evaluated_population if
                            np.isfinite(individual['fitness'])]
        if feasible_fitness:
            mean_satisfaction = np.mean(feasible_fitness)
        else:
            mean_satisfaction = np.nan

        population_diversity = (
        len({tuple(individual['individual']) for individual in evaluated_population}) / population_size)

        # Atualização do histórico
        generation_history.append(generation)
        best_satisfaction_history.append(best_solution['satisfaction'])
        mean_satisfaction_history.append(mean_satisfaction)
        diversity_history.append(population_diversity)
        if (generations_without_improvement >= max_generations_without_improvement):
            break

    execution_time = (time.time() - start_time)

    # 7) Histórico
    history = {
        'generation': generation_history,
        'best_satisfaction': best_satisfaction_history,
        'mean_satisfaction': mean_satisfaction_history,
        'diversity': diversity_history
    }

    # 8) Métricas finais
    total_solutions = (feasible_solutions + infeasible_solutions)
    metrics = {
        'generations': generation,
        'evaluations': total_evaluations,
        'feasible_solutions': feasible_solutions,
        'infeasible_solutions': infeasible_solutions,
        'feasibility_rate': (feasible_solutions / total_solutions if total_solutions > 0 else 0),
        'best_improvements': best_improvements,
        'best_satisfaction': best_solution['satisfaction'],
        'best_coverage': best_solution['coverage'],
        'best_cost': best_solution['total_cost'],
        'active_facilities': sum(best_solution['activation_vector']),
        'initial_diversity': diversity_history[0],
        'final_diversity': diversity_history[-1],
        'generations_without_improvement': generations_without_improvement,
        'execution_time': execution_time
    }

    metrics['initialization_evaluations'] = (initialization_metrics['evaluations'])
    metrics['search_evaluations'] = total_evaluations
    metrics['total_evaluations'] = (initialization_metrics['evaluations'] + total_evaluations)
    metrics['total_feasible_evaluations'] = (initialization_metrics['feasible_solutions'] + feasible_solutions)
    metrics['total_infeasible_evaluations'] = (initialization_metrics['infeasible_solutions'] + infeasible_solutions)

    return best_solution, history, metrics

def Plot_GA(history):  # Plota a evolução do algoritmo genético
    plt.figure(figsize=(10, 6))
    plt.plot(history['generation'], history['mean_satisfaction'], label='Média da população', alpha=0.7)
    plt.plot(history['generation'], history['best_satisfaction'], label='Melhor solução', linewidth=2)
    plt.title('Satisfação Global x Gerações')
    plt.xlabel('Geração')
    plt.ylabel('Satisfação Global')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()

# MILP
# ----------------------------------------------------------------------------------------------------------------------

def MILP3_FLP(df_dist, df_dist_norm, df_atd, df_d, df_f, B, model_config, kts, k_dist, solver_msg=False, time_limit=None, max_iterations=1000):    #MILP para cálculo da máxima cobertura e posterior avaliação da satisfação. Soluções não factíveis são tratadas como no-good cut
    start_time = time.time()
    customers = list(df_d.index)
    facilities = list(df_f.index)

    # 1) Parâmetros de cobertura
    coverage_parameter = {}
    for i in customers:
        for j in facilities:
            distance = df_dist.loc[i, j]
            radius = df_f.loc[j, 'raio']
            if distance <= radius:
                coverage_parameter[i, j] = 1
            else:
                coverage_parameter[i, j] = 0

    # 2) Modelo
    model = pulp.LpProblem("MILP3_Maximum_Coverage_Facility_Location", pulp.LpMaximize)

    # 3) Variáveis de decisão
    # x_j = 1 se a facilidade j estiver aberta
    x = pulp.LpVariable.dicts("x", facilities, cat=pulp.LpBinary)
    # z_i = 1 se o cliente i estiver coberto
    z = pulp.LpVariable.dicts("z", customers,cat=pulp.LpBinary)

    # 4) Função objetivo - Maximização da demanda total coberta.
    # Cada cliente é ponderado por seu ritmo de demanda.
    model += pulp.lpSum(df_d.loc[i, 'ritmo_demanda'] * z[i] for i in customers), "Covered_Demand"

    # 5) Restrição orçamentária
    model += (pulp.lpSum(df_f.loc[j, 'custo'] * x[j] for j in facilities) <= B), "Budget"

    # 6) Restrições de cobertura
    for i in customers:
        model += (z[i] <= pulp.lpSum(coverage_parameter[i, j] * x[j] for j in facilities)), f"Coverage_{i}"

    # 7) Solver
    solver = pulp.COIN_CMD(path=cbc_path, msg=solver_msg, timeLimit=time_limit)

    # 8) Variáveis para armazenamento dos resultados
    iteration = 0
    solution_found = False
    best_solution = None
    iteration_history = []
    total_solver_time = 0.0

    # 9) Processo iterativo
    while (not solution_found and iteration < max_iterations):
        iteration += 1
        print(iteration)
        iteration_start = time.time()
        # Resolve o MILP
        model.solve(solver)
        solver_iteration_time = (time.time() - iteration_start)
        total_solver_time += solver_iteration_time
        status = pulp.LpStatus[model.status]
        #Verificação do status
        if status not in ['Optimal', 'Feasible']:
            break

        #Vetor de ativação encontrado pelo MILP
        activation_vector = [int(round(x[j].value())) for j in facilities]
        #Cobertura encontrada pelo MILP
        covered_customers_milp = sum(int(round(z[i].value())) for i in customers)
        customer_coverage_milp = (covered_customers_milp / len(customers))
        covered_demand_milp = sum(df_d.loc[i, 'ritmo_demanda'] * int(round(z[i].value())) for i in customers)
        total_demand = (df_d['ritmo_demanda'].sum())
        demand_coverage_milp = (covered_demand_milp / total_demand)

        # Avaliação da solução utilizando o modelo original
        (feasible, coverage, satisfaction, total_cost, df_solution) = D_relation(df_dist=df_dist, df_dist_norm=df_dist_norm, kts=kts, k_dist=k_dist, df_atd=df_atd, df_d=df_d, df_f=df_f, activation_vector=activation_vector, B=B, model_config=model_config, rho_max=0.95 ,print_results=False, show_tables=False)
        # Número de facilidades abertas
        active_facilities = sum(activation_vector)
        # Registro da tentativa
        iteration_result = {
            'iteration': iteration,
            'status': status,
            'activation_vector': activation_vector.copy(),
            'milp_customer_coverage': customer_coverage_milp,
            'milp_demand_coverage': demand_coverage_milp,
            'evaluated_coverage': coverage,
            'satisfaction': satisfaction,
            'total_cost': total_cost,
            'active_facilities': active_facilities,
            'feasible': feasible,
            'solver_time': solver_iteration_time}

        iteration_history.append(iteration_result)
        #Se a solução for factível, encerra
        if feasible:
            solution_found = True
            best_solution = {
                'activation_vector': activation_vector,
                'satisfaction': satisfaction,
                'coverage': coverage,
                'customer_coverage': customer_coverage_milp,
                'demand_coverage': demand_coverage_milp,
                'total_cost': total_cost,
                'df_solution': df_solution}

            break

        # No-good cut - Proíbe exatamente o vetor de ativação atual (que é infactível)
        #
        # Para a solução x*:
        #
        # sum(1 - x_j), para x*_j = 1
        #
        # +
        #
        # sum(x_j), para x*_j = 0
        #
        # >= 1
        #
        # Dessa forma, pelo menos uma decisão de ativação deverá mudar
        # na próxima solução.
        # ---------------------------------------------------------------------
        active_set = [j for pos, j in enumerate(facilities) if activation_vector[pos] == 1]
        inactive_set = [j for pos, j in enumerate(facilities) if activation_vector[pos] == 0]
        model += (pulp.lpSum(1 - x[j] for j in active_set) + pulp.lpSum(x[j] for j in inactive_set) >= 1), f"NoGoodCut_{iteration}"

    execution_time = (time.time() - start_time)

    # 10) DataFrames com histórico e métricas
    df_iteration_history = pd.DataFrame(iteration_history)

    # Caso nenhuma solução factível seja encontrada
    if best_solution is None:
        milp3_metrics = {
            'status': status,
            'feasible_solution_found': False,
            'iterations': iteration,
            'execution_time': execution_time,
            'solver_time': total_solver_time,
            'df_iteration_history': df_iteration_history}

        return (None, milp3_metrics)

    milp3_metrics = {
        'status': status,
        'feasible_solution_found': True,
        'iterations': iteration,
        'satisfaction': best_solution['satisfaction'],
        'coverage': best_solution['coverage'],
        'customer_coverage': best_solution['customer_coverage'],
        'demand_coverage': best_solution['demand_coverage'],
        'total_cost': best_solution['total_cost'],
        'active_facilities': sum(best_solution['activation_vector']),
        'execution_time': execution_time,
        'solver_time': total_solver_time,
        'df_iteration_history': df_iteration_history}

    return (best_solution, milp3_metrics)

# MAIN
# ----------------------------------------------------------------------------------------------------------------------
def main():

    # SETUP INICIAL
    # ---------------------------------------------------------------------------
    center = (-19.90323, -44.00285)
    radius = 25
    n_customers = 70000
    n_facilities = 100
    B = 1091
    kts = 0.4
    k_dist = 0.1
    max_attempts = 70
    initial_solution = None
    show_maps = False
    instance_directory = 'data/flp_instance'
    n_exec=20

    # Configuração das heurísticas
    heuristic_config = {
        'use_queue': True,
        'use_distance': True,
        'use_qualitative': True,
        'use_preference': True
    }

    # Configuração do MILP 3
    milp3_max_iterations = 1000

    # Simulated Annealing
    # ---------------------------------------------------------------------------
    initial_temperature = 100000
    cooling_rate = 0.98

    # Algoritmo Genético
    # ---------------------------------------------------------------------------
    population_size = 30
    n_generations = 100
    crossover_rate = 0.8
    mutation_rate = 0.05
    elite_size = 2
    tournament_size = 3
    max_generations_without_improvement = 10

    # IMPORTAR OU GERAR INSTÂNCIA
    # ---------------------------------------------------------------------------
    load_existing_instance = input(
        'Deseja importar uma instância existente?\n'
        '1 - Sim\n'
        '2 - Não\n'
        'Resposta: '
    ).strip()

    if load_existing_instance == '1':
        (df_dist, df_atd, df_d, df_f, demand_points, facilities_points, radius_list) = Load_Instance(directory=instance_directory)
        n_customers = len(df_d)
        n_facilities = len(df_f)
    else:
        demand_points, facilities_points = Locations_Gen(center, radius, n_customers, n_facilities)
        demand_features = D_properties(n_customers, demand_points)
        facility_features, radius_list = F_properties(n_facilities, facilities_points)
        df_dist, df_atd, df_d, df_f = D_prep(demand_features, facility_features)
        Save_Instance(df_dist=df_dist, df_atd=df_atd, df_d=df_d, df_f=df_f, directory=instance_directory)

    # NORMALIZAÇÃO DA MATRIZ DE DISTÂNCIAS
    # ---------------------------------------------------------------------------
    max_distance = df_dist.to_numpy().max()
    min_distance = df_dist.to_numpy().min()
    df_dist_norm = ((max_distance - df_dist) / (max_distance - min_distance))

    # MILP 3
    # ---------------------------------------------------------------------------
    print('\nExecutando MILP 3...')
    best_solution_milp3, milp3_metrics = MILP3_FLP(df_dist=df_dist, df_dist_norm=df_dist_norm, df_atd=df_atd, df_d=df_d,
                                                   df_f=df_f, B=B, model_config=heuristic_config, kts=kts,
                                                   k_dist=k_dist, solver_msg=False, max_iterations=milp3_max_iterations)
    if best_solution_milp3 is not None:
        Show_Result(method_name='MILP3', best_solution=best_solution_milp3, metrics=milp3_metrics,
                    demand_points=demand_points, facilities_points=facilities_points, radius_list=radius_list,
                    show_maps=show_maps)
        print('\nCobertura de clientes do MILP:', best_solution_milp3['customer_coverage'])
        print('Cobertura de demanda do MILP:', best_solution_milp3['demand_coverage'])
        print('Número de iterações:', milp3_metrics['iterations'])
        print('Tempo total no solver:', milp3_metrics['solver_time'])
        print('\nHistórico das soluções avaliadas:')
        display(milp3_metrics['df_iteration_history'])
    else:
        print('MILP 3 não encontrou uma solução factível.')
        print('Status:', milp3_metrics['status'])
        print('Número de iterações:', milp3_metrics['iterations'])
        print('Tempo de execução:', milp3_metrics['execution_time'])
        print('\nHistórico das soluções avaliadas:')
        display(milp3_metrics['df_iteration_history'])

    for i in range(n_exec):
        print("Execução ", n_exec)
        # SOLUÇÃO INICIAL
        # ---------------------------------------------------------------------------
        sa_start_time = time.perf_counter()
        (feasible, coverage, satisfaction, total_cost, df_solution, activation_vector, initialization_metrics) = Sol_inicial(initial_solution=initial_solution, max_attempts=max_attempts, n_facilities=n_facilities, df_dist=df_dist, df_dist_norm=df_dist_norm, df_atd=df_atd, df_d=df_d, df_f=df_f, B=B, model_config=heuristic_config, kts=kts, k_dist=k_dist)
        if feasible:
            print('\nSolução inicial encontrada.')
            print('Vetor de ativação:', activation_vector)
            print('Cobertura:', coverage)
            print('Satisfação:', satisfaction)
            print('Custo:', total_cost)
            display(df_solution)
            # Mapa da solução inicial
            if show_maps:
                initial_map = Map_Plot(demand_points=demand_points, facilities_points=facilities_points, radius_list=radius_list, activation_vector=activation_vector, map_name='FLP_initial_solution', show_inactive=True, save_html=True)
                display(initial_map)

            # SIMULATED ANNEALING
            # -----------------------------------------------------------------------
            best_solution_sa, sa_history, sa_metrics = Simulated_Annealing(initial_satisfaction=satisfaction, initial_coverage=coverage, initial_cost=total_cost, initial_df_solution=df_solution, initial_activation_vector=activation_vector, max_attempts=max_attempts, initial_temperature=initial_temperature, cooling_rate=cooling_rate, df_dist=df_dist, df_dist_norm=df_dist_norm, df_atd=df_atd, df_d=df_d, df_f=df_f, B=B, model_config=heuristic_config, kts=kts, k_dist=k_dist, initialization_metrics=initialization_metrics)
            sa_total_time = (time.perf_counter() - sa_start_time)
            sa_metrics['total_execution_time'] = sa_total_time
            #Plot_SA(sa_history)
            Show_Result(method_name='SA', best_solution=best_solution_sa, metrics=sa_metrics, demand_points=demand_points, facilities_points=facilities_points, radius_list=radius_list, show_maps=show_maps)

            # ALGORITMO GENÉTICO
            # -----------------------------------------------------------------------
            best_solution_ga, ga_history, ga_metrics = Genetic_Algorithm(population_size=population_size, n_generations=n_generations, crossover_rate=crossover_rate, mutation_rate=mutation_rate, elite_size=elite_size, tournament_size=tournament_size, n_facilities=n_facilities, df_dist=df_dist, df_dist_norm=df_dist_norm, df_atd=df_atd, df_d=df_d, df_f=df_f, B=B, model_config=heuristic_config, kts=kts, k_dist=k_dist, max_generations_without_improvement=max_generations_without_improvement)
            #Plot_GA(ga_history)
            Show_Result(method_name='GA', best_solution=best_solution_ga, metrics=ga_metrics, demand_points=demand_points, facilities_points=facilities_points, radius_list=radius_list, show_maps=show_maps)

            # AVALIAÇÃO DAS MELHORES SOLUÇÕES PELO MODELO COMPLETO
            # ------------------------------------------------------------
            full_config = {
                'use_queue': True,
                'use_distance': True,
                'use_qualitative': True,
                'use_preference': True
            }

            # Melhor solução do SA
            _, _, S_full_sa, _, _ = D_relation(df_dist=df_dist, df_dist_norm=df_dist_norm, kts=kts, k_dist=k_dist, df_atd=df_atd, df_d=df_d, df_f=df_f, activation_vector=best_solution_sa['activation_vector'], B=B, model_config=full_config)

            # Melhor solução do GA
            _, _, S_full_ga, _, _ = D_relation(df_dist=df_dist, df_dist_norm=df_dist_norm, kts=kts, k_dist=k_dist, df_atd=df_atd, df_d=df_d, df_f=df_f, activation_vector=best_solution_ga['activation_vector'], B=B, model_config=full_config)

            # SALVAR RESULTADOS DO EXPERIMENTO
            # --------------------------------------------------
            Save_Experiment(
                best_solution_sa=best_solution_sa,
                sa_history=sa_history,
                sa_metrics=sa_metrics,
                best_solution_ga=best_solution_ga,
                ga_history=ga_history,
                ga_metrics=ga_metrics,
                S_full_sa=S_full_sa, S_full_ga=S_full_ga,
                best_solution_milp3=best_solution_milp3,
                milp3_metrics=milp3_metrics,
                filename = f'experimento_{i+1:03d}.xlsx')

        else:
            print(f'\nNão foi possível encontrar uma solução inicial após {max_attempts} tentativas.')

main()