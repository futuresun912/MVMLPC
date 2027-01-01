function run_tests()
% Does not need any benchmark data or a compiler.
setup_mvmlpc();
test_api();
test_equations();
test_transfer();
test_projection();
test_preparation();
test_codes();
end
