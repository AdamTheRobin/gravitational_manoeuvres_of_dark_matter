import stellar_evolution.evolver_function as evolver_function
import stellar_evolution.stellar_observation as stellar_observation
import stellar_evolution.stellar_masses as stellar_masses
import stellar_evolution.stellar_colors as stellar_colors
import evaluation_mode

evolver_result, mean_result = evolver_function.evolve_stellars(stellar_masses.stellar_masses,
                                                               t_num=evaluation_mode.time_bins_num,
                                                               m_num=evaluation_mode.mass_bins_num)

mean_stellar_count = { "stellar_count_database" : evolver_result,
                       "mean_counts" : mean_result,
                       "stellar_colours" : stellar_colors.stellar_colours,
                       "stellar_observation" : {
                           "target_count" : stellar_observation.target_count,
                           "target_density" : stellar_observation.target_density,
                           "total_count" : stellar_observation.total_of_stellar,
                           "stellar_observation" : stellar_observation.stellar_observation,
                       },
                       "stellar_masses" : stellar_masses.stellar_masses}

