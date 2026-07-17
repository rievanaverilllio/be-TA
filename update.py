import os

easy_q = [
    ("Show the first name and last name of employees in state 'MA'.", "SELECT first_name, last_name FROM employee_data WHERE state = 'MA';"),
    ("Show the 10 training records with the highest cost.", "SELECT employee_id, training_cost FROM training_and_development ORDER BY training_cost DESC LIMIT 10;"),
    ("Show the top 10 employee IDs and their work life balance scores.", "SELECT employee_id, work_life_balance_score FROM employee_engagement ORDER BY work_life_balance_score DESC LIMIT 10;"),
    ("List the ID, first name, last name of 20 active employees (where exit date is null).", "SELECT emp_id, first_name, last_name FROM employee_data WHERE exit_date IS NULL LIMIT 20;"),
    ("List the employee ID and training date for the 10 most expensive training sessions.", "SELECT employee_id, training_date FROM training_and_development ORDER BY training_cost DESC LIMIT 10;"),
    ("Show the employee ID and survey date for the first 10 engagement surveys.", "SELECT employee_id, survey_date FROM employee_engagement ORDER BY survey_date ASC LIMIT 10;"),
    ("Show the ID and business unit of the first 10 employees.", "SELECT emp_id, business_unit FROM employee_data ORDER BY emp_id ASC LIMIT 10;"),
    ("Show the training program name and outcome where location is 'Port Greg'.", "SELECT training_program_name, training_outcome FROM training_and_development WHERE location = 'Port Greg';"),
    ("Show the applicant ID and desired salary of the 10 applicants with the highest desired salary.", "SELECT applicant_id, desired_salary FROM recruitment_data ORDER BY desired_salary DESC LIMIT 10;"),
    ("Show the first name, last name, and division of employees who resigned, sorted by start date.", "SELECT first_name, last_name, division FROM employee_data WHERE termination_type = 'Resignation' ORDER BY start_date DESC;"),
    ("Show the 5 most recent application dates from recruitment.", "SELECT application_date FROM recruitment_data ORDER BY application_date DESC LIMIT 5;"),
    ("List the first name and email of employees whose title includes 'Software Engineer'.", "SELECT first_name, ad_email FROM employee_data WHERE title LIKE '%Software Engineer%';"),
    ("List all unique business units from employee data.", "SELECT DISTINCT business_unit FROM employee_data;"),
    ("Show the first name and last name of active employees.", "SELECT first_name, last_name FROM employee_data WHERE employee_status = 'Active';"),
    ("List the first and last names of contract workers with 'Unk' termination type.", "SELECT first_name, last_name FROM employee_data WHERE termination_type = 'Unk' AND employee_type = 'Contract';"),
    ("List the emails of applicants with a Master's degree.", "SELECT email FROM recruitment_data WHERE education_level = 'Master';"),
    ("List the first and last names of all female employees.", "SELECT first_name, last_name FROM employee_data WHERE gender_code = 'Female';"),
    ("Show 10 unique states from the recruitment data in alphabetical order.", "SELECT DISTINCT state FROM recruitment_data ORDER BY state ASC LIMIT 10;"),
    ("List all unique termination types.", "SELECT DISTINCT termination_type FROM employee_data;"),
    ("List the ID and first name of employees who were involuntarily terminated.", "SELECT emp_id, first_name FROM employee_data WHERE termination_type = 'Involuntary';"),
    ("Show the first name and start date of employees hired after 2021-01-01.", "SELECT first_name, start_date FROM employee_data WHERE start_date > '2021-01-01';"),
    ("List the top 5 highest training durations in days.", "SELECT training_duration_days FROM training_and_development ORDER BY training_duration_days DESC LIMIT 5;"),
    ("Show the employee ID and engagement score for 10 survey records.", "SELECT employee_id, engagement_score FROM employee_engagement LIMIT 10;"),
    ("Show the first name and last name of the 5 oldest employees based on date of birth.", "SELECT first_name, last_name FROM employee_data ORDER BY dob ASC LIMIT 5;"),
    ("List all unique pay zones from employee data.", "SELECT DISTINCT pay_zone FROM employee_data;")
]

medium_q = [
    ("How many employees are there in total?", "SELECT COUNT(emp_id) FROM employee_data;"),
    ("How many engagement surveys were taken on each date?", "SELECT survey_date, COUNT(id) FROM employee_engagement GROUP BY survey_date;"),
    ("Show the first name, last name, and satisfaction score for employees with an engagement score of 5.", "SELECT employee_data.first_name, employee_data.last_name, employee_engagement.satisfaction_score FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id WHERE employee_engagement.engagement_score = 5;"),
    ("List the employee's first name, last name, and training cost for the top 10 most expensive training records.", "SELECT employee_data.first_name, employee_data.last_name, training_and_development.training_cost FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id ORDER BY training_and_development.training_cost DESC LIMIT 10;"),
    ("What is the average training cost for each training outcome?", "SELECT training_outcome, AVG(training_cost) FROM training_and_development GROUP BY training_outcome;"),
    ("How many employees are in each business unit?", "SELECT business_unit, COUNT(emp_id) FROM employee_data GROUP BY business_unit;"),
    ("How many employees are in each division?", "SELECT division, COUNT(emp_id) FROM employee_data GROUP BY division;"),
    ("How many training sessions resulted in each outcome?", "SELECT training_outcome, COUNT(id) FROM training_and_development GROUP BY training_outcome;"),
    ("Show the employee ID and survey date for the 20 most recent surveys of currently active employees.", "SELECT employee_data.emp_id, employee_engagement.survey_date FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id WHERE employee_data.employee_status = 'Active' ORDER BY employee_engagement.survey_date DESC LIMIT 20;"),
    ("Show the first name and engagement score for 10 employees.", "SELECT employee_data.first_name, employee_engagement.engagement_score FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id LIMIT 10;"),
    ("What is the average engagement score for each survey date?", "SELECT survey_date, AVG(engagement_score) FROM employee_engagement GROUP BY survey_date;"),
    ("How many engagement surveys have a satisfaction score of 5?", "SELECT COUNT(id) FROM employee_engagement WHERE satisfaction_score = 5;"),
    ("How many training sessions did each trainer conduct?", "SELECT trainer, COUNT(id) FROM training_and_development GROUP BY trainer;"),
    ("How many employees have an engagement score of 5?", "SELECT COUNT(employee_data.emp_id) FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id WHERE employee_engagement.engagement_score = 5;"),
    ("How many training sessions were attended by employees in each business unit?", "SELECT employee_data.business_unit, COUNT(training_and_development.id) FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id GROUP BY employee_data.business_unit;"),
    ("Show the employee's first name, last name, and training program name for 10 training records.", "SELECT employee_data.first_name, employee_data.last_name, training_and_development.training_program_name FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id LIMIT 10;"),
    ("Show the employee ID, first name, last name, and training program name for 10 training records.", "SELECT employee_data.emp_id, employee_data.first_name, employee_data.last_name, training_and_development.training_program_name FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id LIMIT 10;"),
    ("Show the top 10 active employees with the highest engagement scores, including their first name and engagement score.", "SELECT employee_data.first_name, employee_engagement.engagement_score FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id WHERE employee_data.employee_status = 'Active' ORDER BY employee_engagement.engagement_score DESC LIMIT 10;"),
    ("What is the highest desired salary among all applicants?", "SELECT MAX(desired_salary) FROM recruitment_data;"),
    ("Show the employee's first name, division, and survey date for the 10 most recent surveys.", "SELECT employee_data.first_name, employee_data.division, employee_engagement.survey_date FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id ORDER BY employee_engagement.survey_date DESC LIMIT 10;"),
    ("How many employees received each performance score?", "SELECT performance_score, COUNT(emp_id) FROM employee_data GROUP BY performance_score;"),
    ("How many applicants are there for each education level?", "SELECT education_level, COUNT(applicant_id) FROM recruitment_data GROUP BY education_level;"),
    ("How many engagement surveys have an engagement score of 1?", "SELECT COUNT(id) FROM employee_engagement WHERE engagement_score = 1;"),
    ("What is the total training cost for each division?", "SELECT employee_data.division, SUM(training_and_development.training_cost) FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id GROUP BY employee_data.division;"),
    ("How many applicants are there in total?", "SELECT COUNT(applicant_id) FROM recruitment_data;")
]

hard_q = [
    ("Which training programs have a total cost over 10000? Show the program name and total cost.", "SELECT training_program_name, SUM(training_cost) FROM training_and_development GROUP BY training_program_name HAVING SUM(training_cost) > 10000;"),
    ("Show the total training cost for each department, but only for departments with more than 10 employees.", "SELECT employee_data.department_type, SUM(training_and_development.training_cost) FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id GROUP BY employee_data.department_type HAVING COUNT(employee_data.emp_id) > 10;"),
    ("Show the pay zones that have more than 20 employees and their maximum current employee rating.", "SELECT pay_zone, MAX(current_employee_rating) FROM employee_data GROUP BY pay_zone HAVING COUNT(emp_id) > 20;"),
    ("Find the IDs of employees who attended more than 3 training sessions and have an average training duration over 10 days.", "SELECT employee_id FROM training_and_development GROUP BY employee_id HAVING COUNT(id) > 3 AND AVG(training_duration_days) > 10;"),
    ("Show the business unit and employee count for units with more than 50 employees, ordered by highest count.", "SELECT business_unit, COUNT(emp_id) FROM employee_data GROUP BY business_unit HAVING COUNT(emp_id) > 50 ORDER BY COUNT(emp_id) DESC;"),
    ("Find the top 3 trainers with the most sessions, considering only those who taught more than 2 sessions.", "SELECT trainer, COUNT(id) FROM training_and_development GROUP BY trainer HAVING COUNT(id) > 2 ORDER BY COUNT(id) DESC LIMIT 3;"),
    ("Show the first name and total training cost for employees whose total cost exceeds 500, ordered from highest to lowest.", "SELECT employee_data.first_name, SUM(training_and_development.training_cost) FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id GROUP BY employee_data.first_name HAVING SUM(training_and_development.training_cost) > 500 ORDER BY SUM(training_and_development.training_cost) DESC;"),
    ("Show the first name, department, and total training cost for the 10 employees with the highest total training costs.", "SELECT employee_data.first_name, employee_data.department_type, SUM(training_and_development.training_cost) FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id GROUP BY employee_data.first_name, employee_data.department_type ORDER BY SUM(training_and_development.training_cost) DESC LIMIT 10;"),
    ("Find the most recent survey date for each employee. Show the top 10 latest dates along with the employee's first name.", "SELECT employee_data.first_name, MAX(employee_engagement.survey_date) FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id GROUP BY employee_data.first_name ORDER BY MAX(employee_engagement.survey_date) DESC LIMIT 10;"),
    ("Which 3 job functions have the highest average current employee rating?", "SELECT job_function_description, AVG(current_employee_rating) FROM employee_data GROUP BY job_function_description ORDER BY AVG(current_employee_rating) DESC LIMIT 3;"),
    ("Which departments have an average current employee rating below 3? Show the department and average rating.", "SELECT department_type, AVG(current_employee_rating) FROM employee_data GROUP BY department_type HAVING AVG(current_employee_rating) < 3;"),
    ("Show the first name, business unit, and maximum engagement score for the top 10 employees with the highest engagement scores.", "SELECT employee_data.first_name, employee_data.business_unit, MAX(employee_engagement.engagement_score) FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id GROUP BY employee_data.first_name, employee_data.business_unit ORDER BY MAX(employee_engagement.engagement_score) DESC LIMIT 10;"),
    ("Which states have an average employee engagement score strictly greater than 4?", "SELECT employee_data.state FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id GROUP BY employee_data.state HAVING AVG(employee_engagement.engagement_score) > 4;"),
    ("Show the top 10 employees with the most engagement surveys, including their first name and survey count.", "SELECT employee_data.first_name, COUNT(employee_engagement.id) FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id GROUP BY employee_data.first_name ORDER BY COUNT(employee_engagement.id) DESC LIMIT 10;"),
    ("Which job titles in recruitment have an average desired salary above 70000? Sort by highest average salary.", "SELECT job_title, AVG(desired_salary) FROM recruitment_data GROUP BY job_title HAVING AVG(desired_salary) > 70000 ORDER BY AVG(desired_salary) DESC;"),
    ("Which education levels have at least 15 applicants?", "SELECT education_level FROM recruitment_data GROUP BY education_level HAVING COUNT(applicant_id) >= 15;"),
    ("Which locations hosted more than 5 training sessions? Show the location and session count.", "SELECT location, COUNT(id) FROM training_and_development GROUP BY location HAVING COUNT(id) > 5;"),
    ("List the names of supervisors who manage more than 10 employees, in alphabetical order.", "SELECT supervisor FROM employee_data GROUP BY supervisor HAVING COUNT(emp_id) > 10 ORDER BY supervisor ASC;"),
    ("Show the top 5 supervisors with the most employees, including the supervisor's name and employee count.", "SELECT supervisor, COUNT(emp_id) FROM employee_data GROUP BY supervisor ORDER BY COUNT(emp_id) DESC LIMIT 5;"),
    ("Which marital status groups have an average satisfaction score above 3.5?", "SELECT employee_data.marital_desc FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id GROUP BY employee_data.marital_desc HAVING AVG(employee_engagement.satisfaction_score) > 3.5;"),
    ("Show the top 5 trainers who conducted the most sessions, and their session count.", "SELECT trainer, COUNT(id) FROM training_and_development GROUP BY trainer ORDER BY COUNT(id) DESC LIMIT 5;"),
    ("Which division has the lowest average work life balance score, considering only divisions with at least 10 survey responses?", "SELECT employee_data.division FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id GROUP BY employee_data.division HAVING COUNT(employee_engagement.id) >= 10 ORDER BY AVG(employee_engagement.work_life_balance_score) ASC LIMIT 1;"),
    ("Which business units have an average satisfaction score below 3? Show the unit and average score.", "SELECT employee_data.business_unit, AVG(employee_engagement.satisfaction_score) FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id GROUP BY employee_data.business_unit HAVING AVG(employee_engagement.satisfaction_score) < 3;"),
    ("Show the employee ID and training session count for the 10 employees who attended the most trainings.", "SELECT employee_data.emp_id, COUNT(training_and_development.id) FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id GROUP BY employee_data.emp_id ORDER BY COUNT(training_and_development.id) DESC LIMIT 10;"),
    ("Which business units have a total employee training cost exceeding 5000? Sort from highest to lowest cost.", "SELECT employee_data.business_unit, SUM(training_and_development.training_cost) FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id GROUP BY employee_data.business_unit HAVING SUM(training_and_development.training_cost) > 5000 ORDER BY SUM(training_and_development.training_cost) DESC;")
]

extra_q = [
    ("Find the IDs of employees whose training duration was longer than the maximum training duration in the 'Software Engineering' department.", "SELECT employee_id FROM training_and_development WHERE training_duration_days > (SELECT MAX(training_and_development.training_duration_days) FROM training_and_development JOIN employee_data ON training_and_development.employee_id = employee_data.emp_id WHERE employee_data.department_type = 'Software Engineering');"),
    ("Show the first name of the employee in the 'Engineers' division with the highest training cost in that division.", "SELECT employee_data.first_name FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id WHERE employee_data.division = 'Engineers' AND training_and_development.training_cost = (SELECT MAX(training_and_development.training_cost) FROM training_and_development JOIN employee_data ON training_and_development.employee_id = employee_data.emp_id WHERE employee_data.division = 'Engineers');"),
    ("Show the first and last names of employees who attended 'Leadership Training'.", "SELECT first_name, last_name FROM employee_data WHERE emp_id IN (SELECT employee_id FROM training_and_development WHERE training_program_name = 'Leadership Training');"),
    ("List the emails of applicants who have more experience years than applicant 1005.", "SELECT email FROM recruitment_data WHERE years_of_experience > (SELECT years_of_experience FROM recruitment_data WHERE applicant_id = 1005);"),
    ("Find the first names of employees whose training cost is exactly the minimum recorded training cost.", "SELECT employee_data.first_name FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id WHERE training_and_development.training_cost = (SELECT MIN(training_cost) FROM training_and_development);"),
    ("Find the IDs of employees who have a current rating higher than the company average.", "SELECT emp_id FROM employee_data WHERE current_employee_rating > (SELECT AVG(current_employee_rating) FROM employee_data);"),
    ("Show the first name of employees with a satisfaction score lower than the average of all active employees.", "SELECT employee_data.first_name FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id WHERE employee_engagement.satisfaction_score < (SELECT AVG(employee_engagement.satisfaction_score) FROM employee_engagement JOIN employee_data ON employee_engagement.employee_id = employee_data.emp_id WHERE employee_data.employee_status = 'Active');"),
    ("Find the first names of employees whose engagement score equals the maximum recorded score.", "SELECT employee_data.first_name FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id WHERE employee_engagement.engagement_score = (SELECT MAX(engagement_score) FROM employee_engagement);"),
    ("Show the first name of the employee with the longest training duration.", "SELECT employee_data.first_name FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id WHERE training_and_development.training_duration_days = (SELECT MAX(training_duration_days) FROM training_and_development);"),
    ("Which states have an average employee rating higher than the average rating in 'MA'?", "SELECT state FROM employee_data GROUP BY state HAVING AVG(current_employee_rating) > (SELECT AVG(current_employee_rating) FROM employee_data WHERE state = 'MA');"),
    ("Show the first names of applicants whose desired salary is above the average of all applicants.", "SELECT first_name FROM recruitment_data WHERE desired_salary > (SELECT AVG(desired_salary) FROM recruitment_data);"),
    ("Show the first names of employees who were trained by 'Amanda Daniels'.", "SELECT first_name FROM employee_data WHERE emp_id IN (SELECT employee_id FROM training_and_development WHERE trainer = 'Amanda Daniels');"),
    ("What is the business unit of the employee with the lowest current rating?", "SELECT business_unit FROM employee_data WHERE current_employee_rating = (SELECT MIN(current_employee_rating) FROM employee_data);"),
    ("Show the first and last names of employees who are in the same pay zone as 'Edward TRUE'.", "SELECT first_name, last_name FROM employee_data WHERE pay_zone = (SELECT pay_zone FROM employee_data WHERE first_name = 'Edward' AND last_name = 'TRUE');"),
    ("Show the ID and first name of applicants who requested the exact minimum desired salary.", "SELECT applicant_id, first_name FROM recruitment_data WHERE desired_salary = (SELECT MIN(desired_salary) FROM recruitment_data);"),
    ("List the first names of employees whose training cost is above average.", "SELECT employee_data.first_name FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id WHERE training_and_development.training_cost > (SELECT AVG(training_cost) FROM training_and_development);"),
    ("Which departments have an average current employee rating higher than the overall company average?", "SELECT department_type FROM employee_data GROUP BY department_type HAVING AVG(current_employee_rating) > (SELECT AVG(current_employee_rating) FROM employee_data);"),
    ("Show the first names of employees whose training cost is below average.", "SELECT employee_data.first_name FROM employee_data JOIN training_and_development ON employee_data.emp_id = training_and_development.employee_id WHERE training_and_development.training_cost < (SELECT AVG(training_cost) FROM training_and_development);"),
    ("Show the first name and department of employees who took a training in 'Port Greg'.", "SELECT first_name, department_type FROM employee_data WHERE emp_id IN (SELECT employee_id FROM training_and_development WHERE location = 'Port Greg');"),
    ("Show the first and last names of employees with the same title as employee 1005.", "SELECT first_name, last_name FROM employee_data WHERE title = (SELECT title FROM employee_data WHERE emp_id = 1005);"),
    ("Find the first name of the employee with the lowest work life balance score.", "SELECT employee_data.first_name FROM employee_data JOIN employee_engagement ON employee_data.emp_id = employee_engagement.employee_id WHERE employee_engagement.work_life_balance_score = (SELECT MIN(work_life_balance_score) FROM employee_engagement);"),
    ("Show the first names of employees working in the same state as 'Susan Exantus'.", "SELECT first_name FROM employee_data WHERE state = (SELECT state FROM employee_data WHERE first_name = 'Susan' AND last_name = 'Exantus');"),
    ("Show the first names of employees who share the same supervisor as 'Luke Patronick'.", "SELECT first_name FROM employee_data WHERE supervisor = (SELECT supervisor FROM employee_data WHERE first_name = 'Luke' AND last_name = 'Patronick');"),
    ("List the titles of employees whose current rating is higher than the average rating in the 'CCDR' business unit.", "SELECT title FROM employee_data WHERE current_employee_rating > (SELECT AVG(current_employee_rating) FROM employee_data WHERE business_unit = 'CCDR');"),
    ("List the first names of employees whose engagement score equals the average score of their own department.", "SELECT ed.first_name FROM employee_data ed JOIN employee_engagement ee ON ed.emp_id = ee.employee_id WHERE ee.engagement_score = (SELECT AVG(ee2.engagement_score) FROM employee_engagement ee2 JOIN employee_data ed2 ON ee2.employee_id = ed2.emp_id WHERE ed2.department_type = ed.department_type);")
]

with open(r'd:\Vann\TA (SKRIPSI)\Project\text2sql-cot\test-growntruth\growntruth\growntruth_type.txt', 'w') as f:
    f.write("=== Easy ===\n\n")
    for i, (q, a) in enumerate(easy_q, 1):
        f.write(f"TEST {i:03d}\n")
        f.write(f"question: {q}\n")
        f.write(f"answer: {a}\n\n")
        
    f.write("=== Medium ===\n\n")
    for i, (q, a) in enumerate(medium_q, 26):
        f.write(f"TEST {i:03d}\n")
        f.write(f"question: {q}\n")
        f.write(f"answer: {a}\n\n")

    f.write("=== Hard ===\n\n")
    for i, (q, a) in enumerate(hard_q, 51):
        f.write(f"TEST {i:03d}\n")
        f.write(f"question: {q}\n")
        f.write(f"answer: {a}\n\n")
        
    f.write("=== Extra (Nested Query) ===\n\n")
    for i, (q, a) in enumerate(extra_q, 76):
        f.write(f"TEST {i:03d}\n")
        f.write(f"question: {q}\n")
        f.write(f"answer: {a}\n\n")

print("Generated growntruth_type.txt successfully.")
