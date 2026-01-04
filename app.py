import streamlit as st
import pandas as pd
import numpy as np

# 1. SETUP DATA
@st.cache_data
def load_data():
    df = pd.read_csv('Food_and_Nutrition__.csv')
    # Create smaller meal lists
    b = df[['Breakfast Suggestion', 'Calories', 'Protein']].drop_duplicates().head(50)
    l = df[['Lunch Suggestion', 'Calories', 'Protein']].drop_duplicates().head(50)
    d = df[['Dinner Suggestion', 'Calories', 'Protein']].drop_duplicates().head(50)
    s = df[['Snack Suggestion', 'Calories', 'Protein']].drop_duplicates().head(50)
    return b, l, d, s

b_list, l_list, d_list, s_list = load_data()

# 2. DIFFERENTIAL EVOLUTION ENGINE
def run_optimization(target_cal, target_prot, gens=50):
    pop_size = 20
    # Bounds for meal indices
    bounds = [len(b_list)-1, len(l_list)-1, len(d_list)-1, len(s_list)-1]
    pop = np.array([[np.random.randint(0, b+1) for b in bounds] for _ in range(pop_size)])
    
    history = []
    
    for g in range(gens):
        for i in range(pop_size):
            idxs = [idx for idx in range(pop_size) if idx != i]
            r1, r2, r3 = pop[np.random.choice(idxs, 3, replace=False)]
            
            # Mutation & Crossover
            mutant = np.clip(r1 + 0.8 * (r2 - r3), 0, bounds).astype(int)
            
            # Fitness (How close to targets?)
            def fitness(ind):
                c = b_list.iloc[ind[0]]['Calories'] + l_list.iloc[ind[1]]['Calories'] + \
                    d_list.iloc[ind[2]]['Calories'] + s_list.iloc[ind[3]]['Calories']
                p = b_list.iloc[ind[0]]['Protein'] + l_list.iloc[ind[1]]['Protein'] + \
                    d_list.iloc[ind[2]]['Protein'] + s_list.iloc[ind[3]]['Protein']
                return np.sqrt((c - target_cal)**2 + (p - target_prot)**2)
            
            if fitness(mutant) < fitness(pop[i]):
                pop[i] = mutant
        
        history.append(fitness(pop[np.argmin([fitness(ind) for ind in pop])]))
    
    return pop[np.argmin([fitness(ind) for ind in pop])], history

# 3. STREAMLIT INTERFACE
st.title("🥗 Evolutionary Diet Optimizer")
st.write("Using Differential Evolution to meet your nutritional goals.")

st.sidebar.header("Targets")
t_cal = st.sidebar.slider("Calories", 1200, 3000, 2000)
t_prot = st.sidebar.slider("Protein (g)", 40, 200, 100)

if st.button("Optimize My Diet"):
    best_plan, history = run_optimization(t_cal, t_prot)
    
    st.subheader("Recommended Meals")
    st.write(f"🍳 **Breakfast:** {b_list.iloc[best_plan[0]]['Breakfast Suggestion']}")
    st.write(f"🥗 **Lunch:** {l_list.iloc[best_plan[1]]['Lunch Suggestion']}")
    st.write(f"🍲 **Dinner:** {d_list.iloc[best_plan[2]]['Dinner Suggestion']}")
    st.write(f"🍎 **Snack:** {s_list.iloc[best_plan[3]]['Snack Suggestion']}")
    
    st.subheader("Performance Analysis (Convergence)")
    st.line_chart(history)
