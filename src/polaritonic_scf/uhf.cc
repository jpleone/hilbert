/* 
 *  @BEGIN LICENSE
 * 
 *  Hilbert: a space for quantum chemistry plugins to Psi4 
 * 
 *  Copyright (c) 2020 by its authors (LICENSE).
 * 
 *  The copyrights for code used from other parties are included in
 *  the corresponding files.
 * 
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU Lesser General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 * 
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU Lesser General Public License for more details.
 * 
 *  You should have received a copy of the GNU Lesser General Public License
 *  along with this program.  If not, see http://www.gnu.org/licenses/.
 * 
 *  @END LICENSE
 */

#include <psi4/psi4-dec.h>
#include <psi4/liboptions/liboptions.h>
#include <psi4/libpsio/psio.hpp>

#include <psi4/libmints/wavefunction.h>
#include <psi4/libmints/mintshelper.h>
#include <psi4/libmints/matrix.h>
#include <psi4/libmints/vector.h>
#include <psi4/libmints/basisset.h>
#include <psi4/lib3index/dftensor.h>
#include <psi4/libqt/qt.h>

// jk object
#include <psi4/libfock/jk.h>

// diis solver
#include <misc/diis.h>

#include "uhf.h"

#include <algorithm>
#include <vector>

namespace {
size_t matrix_storage(const std::shared_ptr<psi::Matrix>& matrix) {
    size_t size = 0;
    for (int h = 0; h < matrix->nirrep(); ++h)
        size += static_cast<size_t>(matrix->rowspi()[h]) * matrix->colspi()[h ^ matrix->symmetry()];
    return size;
}

std::vector<double> pack_matrix(const std::shared_ptr<psi::Matrix>& matrix) {
    std::vector<double> packed(matrix_storage(matrix));
    size_t offset = 0;
    for (int h = 0; h < matrix->nirrep(); ++h) {
        size_t size = static_cast<size_t>(matrix->rowspi()[h]) * matrix->colspi()[h ^ matrix->symmetry()];
        if (size) std::copy(matrix->pointer(h)[0], matrix->pointer(h)[0] + size, packed.begin() + offset);
        offset += size;
    }
    return packed;
}

void unpack_matrix(const std::vector<double>& packed, const std::shared_ptr<psi::Matrix>& matrix) {
    size_t offset = 0;
    for (int h = 0; h < matrix->nirrep(); ++h) {
        size_t size = static_cast<size_t>(matrix->rowspi()[h]) * matrix->colspi()[h ^ matrix->symmetry()];
        if (size) std::copy(packed.begin() + offset, packed.begin() + offset + size, matrix->pointer(h)[0]);
        offset += size;
    }
}

std::shared_ptr<psi::Matrix> occupied_orbitals(const std::shared_ptr<psi::Matrix>& C,
                                               const psi::Dimension& occupied) {
    auto result = std::make_shared<psi::Matrix>("Occupied orbitals", C->rowspi(), occupied);
    for (int h = 0; h < C->nirrep(); ++h) {
        if (occupied[h] == 0) continue;
        for (int row = 0; row < C->rowspi()[h]; ++row)
            std::copy(C->pointer(h)[row], C->pointer(h)[row] + occupied[h], result->pointer(h)[row]);
    }
    return result;
}
}

namespace hilbert{ 

PolaritonicUHF::PolaritonicUHF(std::shared_ptr<Wavefunction> reference_wavefunction, Options& options_):
    PolaritonicHF(reference_wavefunction,options_) {
    common_init();
}

PolaritonicUHF::~PolaritonicUHF() {
}

void PolaritonicUHF::common_init() {

    outfile->Printf("\n\n");
    outfile->Printf( "        *******************************************************\n");
    outfile->Printf( "        *                                                     *\n");
    outfile->Printf( "        *                                                     *\n");
    outfile->Printf( "        *    Polaritonic UHF                                  *\n");
    outfile->Printf( "        *                                                     *\n");
    outfile->Printf( "        *                                                     *\n");
    outfile->Printf( "        *******************************************************\n");

    same_a_b_orbs_ = false;
    same_a_b_dens_ = false;

    // check SCF type
    if ( options_.get_str("SCF_TYPE") != "DF" && options_.get_str("SCF_TYPE") != "CD" && options_.get_str("SCF_TYPE") != "PK") {
        throw PsiException("invalid SCF_TYPE for qed-uhf",__FILE__,__LINE__);
    }

    // this code only works in the coheren-state basis
    if ( !options_.get_bool("USE_COHERENT_STATE_BASIS") ) {
        // but there is only a problem if we are relaxing the orbitals:
        if ( options_.get_bool("QED_USE_RELAXED_ORBITALS") ) {
            throw PsiException("polaritonic uhf can only relax orbitals within the coherent-state basis", __FILE__, __LINE__); 
        }
    }

}

double PolaritonicUHF::compute_energy() {

    // grab the one-electron integrals from MintsHelper:
    std::shared_ptr<MintsHelper> mints (new MintsHelper(reference_wavefunction_));

    // one-electron kinetic energy integrals
    std::shared_ptr<Matrix> T = mints->so_kinetic();

    // one-electron potential energy integrals
    std::shared_ptr<Matrix> V = mints->so_potential();

    // build the core hamiltonian
    std::shared_ptr<Matrix> h = (std::shared_ptr<Matrix>)(new Matrix(T));
    h->add(V);

    // get primary basis:
    std::shared_ptr<BasisSet> primary = reference_wavefunction_->get_basisset("ORBITAL");

    // JK object
    std::shared_ptr<JK> jk;

    int nQ = 0;
    if ( options_.get_str("SCF_TYPE") == "DF" ) {

        // get auxiliary basis:
        std::shared_ptr<BasisSet> auxiliary = reference_wavefunction_->get_basisset("DF_BASIS_SCF");

        // total number of auxiliary basis functions
        nQ = auxiliary->nbf();

        //std::shared_ptr<DiskDFJK> myjk = (std::shared_ptr<DiskDFJK>)(new DiskDFJK(primary,auxiliary,options_));
        jk = (std::shared_ptr<DiskDFJK>)(new DiskDFJK(primary,auxiliary,options_));

    }else if ( options_.get_str("SCF_TYPE") == "CD" ) {

        jk = (std::shared_ptr<CDJK>)(new CDJK(primary,options_,options_.get_double("CHOLESKY_TOLERANCE")));

    }else if ( options_.get_str("SCF_TYPE") == "PK" ) {

        jk = (std::shared_ptr<PKJK>)(new PKJK(primary,options_));
    }

    // memory for jk (say, 80% of what is available)
    jk->set_memory(0.8 * memory_);

    // integral cutoff
    jk->set_cutoff(options_.get_double("INTS_TOLERANCE"));

    // Do J/K, Not wK 
    jk->set_do_J(true);
    jk->set_do_K(true);
    jk->set_do_wK(false);

    jk->initialize();

    // grab some input options_
    double e_convergence = options_.get_double("E_CONVERGENCE");
    double d_convergence = options_.get_double("D_CONVERGENCE");
    int maxiter          = options_.get_int("MAXITER");

    outfile->Printf("\n");
    outfile->Printf("    No. basis functions:            %5i\n",nso_);
    if ( options_.get_str("SCF_TYPE") == "DF" ) {
        outfile->Printf("    No. auxiliary basis functions:  %5i\n",nQ);
    }else if ( options_.get_str("SCF_TYPE") == "CD" ) {
        outfile->Printf("    cholesky_tolerance:             %5le\n",options_.get_double("CHOLESKY_TOLERANCE"));
    }
    outfile->Printf("    No. alpha electrons:            %5i\n",nalpha_);
    outfile->Printf("    No. beta electrons:             %5i\n",nbeta_);
    outfile->Printf("    e_convergence:             %10.3le\n",e_convergence);
    outfile->Printf("    d_convergence:             %10.3le\n",d_convergence);
    outfile->Printf("    maxiter:                        %5i\n",maxiter);
    outfile->Printf("\n");
    outfile->Printf("\n");


    // allocate memory for eigenvectors and eigenvalues of the overlap matrix
    auto Sevec = S_->clone();
    auto Seval = std::make_shared<Vector>(nsopi_);

    // build S^(-1/2) symmetric orthogonalization matrix
    S_->diagonalize(Sevec,Seval);

    auto Shalf = S_->clone();
    Shalf->zero();
    for (int hsym = 0; hsym < nirrep_; ++hsym) {
        for (int mu = 0; mu < nsopi_[hsym]; mu++)
            Shalf->pointer(hsym)[mu][mu] = 1.0 / sqrt(Seval->get(hsym, mu));
    }

    // transform Seval back to nonorthogonal basis
    Shalf->back_transform(Sevec);

    // allocate memory for F' and its eigenvectors and eigenvalues
    auto Fevec_a = Fa_->clone();
    auto Fevec_b = Fb_->clone();
    std::shared_ptr<Matrix> Fprime_a ( new Matrix(Fa_) );
    std::shared_ptr<Matrix> Fprime_b ( new Matrix(Fb_) );

/*
    // core guess ... shouldn't be necessary since we're starting from an existing reference

    // form F' = ST^(-1/2) F S^(-1/2), where F = h
    Fa_->copy(h);
    Fprime->transform(Shalf);

    // diagonalize F' to obtain C'
    Fprime->diagonalize(Fevec,Feval,ascending);

    // Find C = S^(-1/2)C'
    Ca_->gemm(false,false,1.0,Shalf,Fevec,0.0);

    // Construct density from C
    C_DGEMM('n','t',nso_,nso_,nalpha_,1.0,&(Ca_->pointer()[0][0]),nso_,&(Ca_->pointer()[0][0]),nso_,0.0,&(Fprime->pointer()[0][0]),nso_);
    Da_->copy(Fprime);
*/

    if ( !options_.get_bool("QED_USE_RELAXED_ORBITALS") && !use_coherent_state_basis_ ) {
        throw PsiException("QED_USE_RELAXED_ORBITALS false is not compatible with USE_COHERENT_STATE_BASIS false",__FILE__,__LINE__);
    }

    if (options_.get_bool("GUESS_MIX")) {
        if (Ca_->nirrep() == 1) {
            outfile->Printf("  Mixing alpha HOMO/LUMO orbitals (%d,%d)\n\n", nalpha_, nalpha_ + 1);
            Ca_->rotate_columns(0, nalpha_ - 1, nalpha_, M_PI * 0.25);
            Cb_->rotate_columns(0, nbeta_ - 1, nbeta_, -M_PI * 0.25);
            // Construct density from C
            C_DGEMM('n','t',nso_,nso_,nalpha_,1.0,&(Ca_->pointer()[0][0]),nso_,&(Ca_->pointer()[0][0]),nso_,0.0,&(Da_->pointer()[0][0]),nso_);
            C_DGEMM('n','t',nso_,nso_,nbeta_,1.0,&(Cb_->pointer()[0][0]),nso_,&(Cb_->pointer()[0][0]),nso_,0.0,&(Db_->pointer()[0][0]),nso_);
        } else {
            throw PsiException("Warning: cannot mix alpha HOMO/LUMO orbitals. Run in C1 symmetry.", __FILE__, __LINE__);
                                 
        }
    }

    energy_  = enuc_;
    if ( options_.get_bool("QED_USE_RELAXED_ORBITALS") ) {
        energy_  += average_electric_dipole_self_energy_;
    }
    energy_ += 0.5 * Da_->vector_dot(h);
    energy_ += 0.5 * Db_->vector_dot(h);
    energy_ += 0.5 * Da_->vector_dot(Fa_);
    energy_ += 0.5 * Db_->vector_dot(Fb_);

    // SCF iterations

    double e_last    = 0.0;
    double dele      = 0.0;
    double gnorm_a   = 0.0;
    double gnorm_b   = 0.0;

    outfile->Printf("\n");
    outfile->Printf("    Guess energy:  %20.12lf\n",energy_);
    outfile->Printf("\n");
    outfile->Printf("    ==>  Begin SCF Iterations <==\n");
    outfile->Printf("\n");
    outfile->Printf("    ");
    outfile->Printf(" Iter ");
    outfile->Printf("              energy ");
    outfile->Printf("                  dE ");
    outfile->Printf("         RMS |[F,P]| ");
    outfile->Printf("\n");

    const size_t diis_block_size = matrix_storage(Fprime_a);
    std::shared_ptr<DIIS> diis (new DIIS(2 * diis_block_size));

    int iter = 0;
    do {

        e_last = energy_;

        // grab occupied orbitals (the first nalpha)
        auto myCa = occupied_orbitals(Ca_, nalphapi_);
        auto myCb = occupied_orbitals(Cb_, nbetapi_);

        // push occupied orbitals onto JK object
        std::vector< std::shared_ptr<Matrix> >& C_left  = jk->C_left();
        C_left.clear();
        C_left.push_back(myCa);
        C_left.push_back(myCb);

        // form J/K
        jk->compute();

        std::shared_ptr<Matrix> oei (new Matrix(h));

        if ( n_photon_states_ > 1 || options_.get_bool("USE_COHERENT_STATE_BASIS") ) {

            update_cavity_terms();

            // dipole self energy ... ignore if not relaxing the orbitals

            if ( options_.get_bool("QED_USE_RELAXED_ORBITALS") ) {

                // e-n term: 1/2 lambda^2 * 2 de ( dn - <d> )
                if (oei->symmetry() == scaled_e_n_dipole_squared_->symmetry())
                    oei->axpy(1.0,scaled_e_n_dipole_squared_);

                // one-electron part of e-e term 
                oei->axpy(-1.0,quadrupole_scaled_sum_);

                // two-electron part of e-e term (J)
                double scaled_mu_a = Da_->symmetry() == dipole_scaled_sum_->symmetry()
                                             ? Da_->vector_dot(dipole_scaled_sum_) : 0.0;
                double scaled_mu_b = Db_->symmetry() == dipole_scaled_sum_->symmetry()
                                             ? Db_->vector_dot(dipole_scaled_sum_) : 0.0;

                if (scaled_mu_a != 0.0) jk->J()[0]->axpy(scaled_mu_a,dipole_scaled_sum_);
                if (scaled_mu_b != 0.0) jk->J()[1]->axpy(scaled_mu_b,dipole_scaled_sum_);

                //Fa_->axpy(scaled_mu_a,dipole_scaled_sum_);
                //Fa_->axpy(scaled_mu_b,dipole_scaled_sum_);

                //Fb_->axpy(scaled_mu_a,dipole_scaled_sum_);
                //Fb_->axpy(scaled_mu_b,dipole_scaled_sum_);

                // two-electron part of e-e term (K)

                // Kpq += mu_pr * mu_qs * Drs
                auto tmp = std::make_shared<Matrix>("dipole density", dipole_scaled_sum_->rowspi(),
                                                    Da_->colspi(),
                                                    dipole_scaled_sum_->symmetry() ^ Da_->symmetry());
                tmp->gemm(false, false, 1.0, dipole_scaled_sum_, Da_, 0.0);
                jk->K()[0]->gemm(false, true, 1.0, tmp, dipole_scaled_sum_, 1.0);
                tmp->gemm(false, false, 1.0, dipole_scaled_sum_, Db_, 0.0);
                jk->K()[1]->gemm(false, true, 1.0, tmp, dipole_scaled_sum_, 1.0);

            }
        }

        // form Fa = h + Ja + Jb - Ka
        Fa_->copy(oei);
        Fa_->add(jk->J()[0]);
        Fa_->add(jk->J()[1]);
        Fa_->subtract(jk->K()[0]);

        Fb_->copy(oei);
        Fb_->add(jk->J()[0]);
        Fb_->add(jk->J()[1]);
        Fb_->subtract(jk->K()[1]);

        // Construct density from C
        Da_->gemm(false, true, 1.0, myCa, myCa, 0.0);
        Db_->gemm(false, true, 1.0, myCb, myCb, 0.0);

        // evaluate the current energy, E = D(H+F) + Enuc
        energy_  = enuc_;
        if ( options_.get_bool("QED_USE_RELAXED_ORBITALS") ) {
            energy_  += average_electric_dipole_self_energy_;
        }

        energy_ += Da_->vector_dot(oei);
        energy_ += Db_->vector_dot(oei);

        energy_ += 0.5 * Da_->vector_dot(jk->J()[0]);
        energy_ += 0.5 * Da_->vector_dot(jk->J()[1]);
        energy_ -= 0.5 * Da_->vector_dot(jk->K()[0]);

        energy_ += 0.5 * Db_->vector_dot(jk->J()[0]);
        energy_ += 0.5 * Db_->vector_dot(jk->J()[1]);
        energy_ -= 0.5 * Db_->vector_dot(jk->K()[1]);

        // dele
        dele = energy_ - e_last;

        // form F' = ST^(-1/2) F S^(-1/2)
        Fprime_a->copy(Fa_);
        Fprime_a->transform(Shalf);

        Fprime_b->copy(Fb_);
        Fprime_b->transform(Shalf);

        // The error vector in DIIS for SCF is defined as 
        // the orbital gradient, in the orthonormal basis:
        // 
        // ST^{-1/2} [FDS - SDF] S^{-1/2}

        std::shared_ptr<Matrix> grad_a = OrbitalGradient(Da_,Fa_,Shalf);
        std::shared_ptr<Matrix> grad_b = OrbitalGradient(Db_,Fb_,Shalf);

        // We will use the RMS of the orbital gradient 
        // to monitor convergence.
        gnorm_a = grad_a->rms();
        gnorm_b = grad_b->rms();

        // DIIS extrapolation
        auto packed_fa = pack_matrix(Fprime_a);
        auto packed_fb = pack_matrix(Fprime_b);
        auto packed_ga = pack_matrix(grad_a);
        auto packed_gb = pack_matrix(grad_b);
        diis->WriteVector(packed_fa.data(), packed_fb.data());
        diis->WriteErrorVector(packed_ga.data(), packed_gb.data());
        diis->Extrapolate(packed_fa.data(), packed_fb.data());
        unpack_matrix(packed_fa, Fprime_a);
        unpack_matrix(packed_fb, Fprime_b);

        // Diagonalize F' to obtain C'
        Fprime_a->diagonalize(Fevec_a,epsilon_a_,ascending);
        Fprime_b->diagonalize(Fevec_b,epsilon_b_,ascending);

        // Find C = S^(-1/2)C'
        Ca_->gemm(false,false,1.0,Shalf,Fevec_a,0.0);
        Cb_->gemm(false,false,1.0,Shalf,Fevec_b,0.0);

        outfile->Printf("    %5i %20.12lf %20.12lf %20.12lf\n",iter,energy_,dele,0.5 * (gnorm_a + gnorm_b)); 

        iter++;
        if ( iter > maxiter ) break;

    }while(fabs(dele) > e_convergence || 0.5 * (gnorm_a + gnorm_b) > d_convergence );

    outfile->Printf("\n");
    if ( iter > maxiter && options_.get_bool("FAIL_ON_MAXITER") ){
        throw PsiException("Maximum number of iterations exceeded!",__FILE__,__LINE__);
    } else if ( iter > maxiter ) {
        outfile->Printf("    SCF iterations did not converge!\n");
    } else {
        outfile->Printf("    SCF iterations converged!\n");
    }
    outfile->Printf("\n");

    // evaluate dipole self energy
    if ( n_photon_states_ > 1 ) {
        evaluate_dipole_self_energy();
    }

    evaluate_dipole_variance();

    compute_s2();

    outfile->Printf("    * Polaritonic UHF total energy: %20.12lf\n",energy_);

    Process::environment.globals["SCF TOTAL ENERGY"] = energy_;

    Process::environment.globals["CURRENT ENERGY"] = energy_;

    // print orbital energies
    epsilon_a_->print();
    epsilon_b_->print();

    // update cavity terms once more
    if ( n_photon_states_ > 1 ) {
        update_cavity_terms();
    } 

    return energy_;

}

// compute <S^2>
void PolaritonicUHF::compute_s2() {

    double ms = 0.5 * (nalpha_ - nbeta_);
    double s2_expected = ms*(ms+1);

    // <S^2> = <S^2_expected> + N_b - |<i_a|j_b>|^2

    double dN = 0.0;

    auto Cocc_a = occupied_orbitals(Ca_, nalphapi_);
    auto Cocc_b = occupied_orbitals(Cb_, nbetapi_);
    auto Ht = std::make_shared<Matrix>("S Cb", nsopi_, nbetapi_);
    auto Ft = std::make_shared<Matrix>("Ca^T S Cb", nalphapi_, nbetapi_);
    Ht->gemm(false, false, 1.0, S_, Cocc_b, 0.0);
    Ft->gemm(true, false, 1.0, Cocc_a, Ht, 0.0);
    dN = Ft->vector_dot(Ft);

    double s2 = s2_expected + nbeta_ - dN;

    outfile->Printf("\n");
    outfile->Printf("    <S^2> Expected: %20.12lf\n",s2_expected);
    outfile->Printf("    <S^2> Observed: %20.12lf\n",s2);
    outfile->Printf("\n");
    
}

} // End namespaces
