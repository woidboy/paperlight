conf = configuration_data()
conf.set('PYTHON', python.find_installation('python3').full_path())
conf.set('VERSION', meson.project_version())
conf.set('pkgdatadir', pkgdatadir)
conf.set('localedir', get_option('prefix') / get_option('localedir'))

configure_file(
  input: 'paperlight.in',
  output: 'paperlight',
  configuration: conf,
  install: true,
  install_dir: get_option('bindir'),
  install_mode: 'rwxr-xr-x',
)

install_data(
  'paperlight/__init__.py',
  'paperlight/camera.py',
  'paperlight/cropeditor.py',
  'paperlight/detect.py',
  'paperlight/main.py',
  'paperlight/ocr.py',
  'paperlight/orientation.py',
  'paperlight/pdf.py',
  'paperlight/portal.py',
  'paperlight/process.py',
  'paperlight/window.py',
  'paperlight/zoomview.py',
  'paperlight/style.css',
  install_dir: pkgdatadir / 'paperlight',
)
