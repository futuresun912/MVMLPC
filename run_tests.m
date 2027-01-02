function run_tests()
% Does not need any benchmark data or a compiler.
root=setup_mvmlpc();
old=path;guard=onCleanup(@()path(old)); %#ok<NASGU>
addpath(fullfile(root,'tests'));
test_api();
test_equations();
test_transfer();
test_projection();
test_preparation();
test_codes();
test_adaptive();
test_predict_fast();
test_pruning();
test_response();
test_compile();
test_speed4();
test_press();
test_sparse5();
test_fit5();
test_infer5();
test_design6();
test_fit6();
test_sparse6();
test_shrink6();
test_calibrate7();
test_budget7();
test_infer7();
test_structure7();
test_solver_speed();
test_code_path();
test_path();
end
